"""Shared classical-CAN contracts; payload masks use little-endian uint64 bits."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import math
import re
from typing import Iterable, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, field_validator, model_validator


class AttackType(str, Enum):
    NORMAL = "Normal"
    DOS = "DoS"
    FUZZY = "Fuzzy"
    SPOOFING = "Spoofing"
    REPLAY = "Replay"
    MASQUERADE = "Masquerade"

    @classmethod
    def _missing_(cls, value):
        if isinstance(value, str):
            return next((v for v in cls if value.lower() in (v.name.lower(), v.value.lower())), None)
        return None


@dataclass(frozen=True, slots=True)
class CANFrame:
    timestamp: float
    arbitration_id: int
    dlc: int
    data: bytes
    is_extended_id: bool = False
    is_remote_frame: bool = False
    is_attack: bool = False
    attack_type: AttackType = AttackType.NORMAL

    def __post_init__(self):
        if not math.isfinite(self.timestamp):
            raise ValueError("timestamp must be finite")
        if not 0 <= self.arbitration_id <= (0x1FFFFFFF if self.is_extended_id else 0x7FF):
            raise ValueError("CAN ID outside IDE range")
        if not 0 <= self.dlc <= 8:
            raise ValueError("classical CAN DLC must be 0..8")
        object.__setattr__(self, "data", bytes(self.data))
        object.__setattr__(self, "attack_type", AttackType(self.attack_type))
        if len(self.data) != (0 if self.is_remote_frame else self.dlc):
            raise ValueError("payload length must equal DLC (RTR carries no data)")
        if self.is_attack != (self.attack_type != AttackType.NORMAL):
            raise ValueError("is_attack and attack_type disagree")


@dataclass
class CANWindow:
    """Contiguous struct-of-arrays storage, with no per-frame Python objects.

    Variable length (normally <=64) before encoding. Slices of a session's
    arrays are zero-copy. Predecessors always refer to frames BEFORE this window.
    source_indices=-1 denotes a synthetic inserted frame.
    """
    timestamps: np.ndarray
    arbitration_ids: np.ndarray
    dlc: np.ndarray
    payload: np.ndarray
    is_extended_id: np.ndarray
    is_remote_frame: np.ndarray
    is_attack: np.ndarray
    attack_types: np.ndarray
    source_indices: np.ndarray
    prev_ts_by_id: dict[int, float] = field(default_factory=dict)
    prev_payload_by_id: dict[int, bytes] = field(default_factory=dict)
    annotation: AlertOutput | None = None
    dbc_messages: dict[int, DBCMessageSpec] = field(default_factory=dict)

    @classmethod
    def from_frames(cls, frames: Iterable[CANFrame], *, source_indices=None,
                    prev_ts_by_id=None, prev_payload_by_id=None):
        frames = list(frames)
        n = len(frames)
        payload = np.zeros((n, 8), dtype=np.uint8)
        for i, f in enumerate(frames):
            payload[i, :len(f.data)] = np.frombuffer(f.data, dtype=np.uint8)
        return cls(
            np.array([f.timestamp for f in frames], dtype=np.float64),
            np.array([f.arbitration_id for f in frames], dtype=np.int64),
            np.array([f.dlc for f in frames], dtype=np.uint8), payload,
            np.array([f.is_extended_id for f in frames], dtype=bool),
            np.array([f.is_remote_frame for f in frames], dtype=bool),
            np.array([f.is_attack for f in frames], dtype=bool),
            np.array([list(AttackType).index(f.attack_type) for f in frames], dtype=np.uint8),
            np.arange(n, dtype=np.int64) if source_indices is None else np.asarray(source_indices, dtype=np.int64),
            dict(prev_ts_by_id or {}), dict(prev_payload_by_id or {}),
        )

    def __post_init__(self):
        n = len(self.timestamps)
        if self.payload.shape != (n, 8) or any(len(getattr(self, k)) != n for k in
                ("arbitration_ids", "dlc", "is_extended_id", "is_remote_frame", "is_attack", "attack_types", "source_indices")):
            raise ValueError("inconsistent window array shapes")
        if not np.isfinite(self.timestamps).all() or np.any(self.dlc > 8):
            raise ValueError("invalid timestamp or DLC")
        if np.any(self.arbitration_ids < 0) or np.any(self.arbitration_ids > np.where(self.is_extended_id, 0x1FFFFFFF, 0x7FF)):
            raise ValueError("CAN ID outside IDE range")
        if np.any(self.attack_types >= len(AttackType)) or np.any(self.is_attack != (self.attack_types != 0)):
            raise ValueError("inconsistent attack labels")

    def __len__(self):
        return len(self.timestamps)

    def __getitem__(self, item):
        if isinstance(item, slice):
            # Callers extracting windows must supply the predecessor at the slice start.
            return CANWindow(*(getattr(self, k)[item] for k in (
                "timestamps", "arbitration_ids", "dlc", "payload", "is_extended_id",
                "is_remote_frame", "is_attack", "attack_types", "source_indices")))
        i = int(item)
        return CANFrame(float(self.timestamps[i]), int(self.arbitration_ids[i]), int(self.dlc[i]),
                        b"" if self.is_remote_frame[i] else self.payload[i, :self.dlc[i]].tobytes(),
                        bool(self.is_extended_id[i]), bool(self.is_remote_frame[i]),
                        bool(self.is_attack[i]), list(AttackType)[int(self.attack_types[i])])

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def copy(self):
        from copy import deepcopy
        return deepcopy(self)


@dataclass(frozen=True)
class SignalSpec:
    name: str
    start_bit: int
    bit_length: int
    byte_order: Literal["little_endian", "big_endian"] = "little_endian"
    is_signed: bool = False
    scale: float = 1.0
    offset: float = 0.0
    unit: str = ""
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self):
        if self.byte_order not in ("little_endian", "big_endian") or not 1 <= self.bit_length <= 64 or not 0 <= self.start_bit < 64:
            raise ValueError("invalid signal layout")
        if max(self.bit_positions()) >= 64:
            raise ValueError("signal extends beyond classical CAN payload")
        if not math.isfinite(self.scale) or not math.isfinite(self.offset):
            raise ValueError("non-finite signal conversion")

    def bit_positions(self):
        pos = self.start_bit
        result = []
        for _ in range(self.bit_length):
            result.append(pos)
            pos = pos + 1 if self.byte_order == "little_endian" else (pos + 15 if pos % 8 == 0 else pos - 1)
        return result

    def decode(self, payload: bytes) -> float:
        positions = self.bit_positions()
        if max(positions) >= len(payload) * 8:
            raise ValueError(f"short payload for {self.name}")
        bits = [(payload[p // 8] >> (p % 8)) & 1 for p in positions]
        raw = sum(b << i for i, b in enumerate(bits)) if self.byte_order == "little_endian" else int("".join(map(str, bits)), 2)
        if self.is_signed and raw & (1 << (self.bit_length - 1)):
            raw -= 1 << self.bit_length
        return raw * self.scale + self.offset


@dataclass
class DBCMessageSpec:
    arbitration_id: int
    name: str
    dlc: int
    signals: list[SignalSpec] = field(default_factory=list)
    is_extended_id: bool = False

    def decode(self, payload: bytes) -> dict[str, float]:
        return {s.name: s.decode(payload) for s in self.signals}


class AlertOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    alert: StrictBool
    severity: Literal["none", "low", "medium", "high", "critical"]
    attack_type: AttackType
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False, strict=True)
    anomalous_frame_indices: list[StrictInt]
    target_can_ids: list[str]
    forensic_summary: str = Field(min_length=1)

    @field_validator("anomalous_frame_indices")
    @classmethod
    def validate_indices(cls, value):
        if any(not 0 <= i < 64 for i in value) or len(value) != len(set(value)):
            raise ValueError("frame indices must be unique and in 0..63")
        return value

    @field_validator("target_can_ids")
    @classmethod
    def validate_ids(cls, value):
        if any(not re.fullmatch(r"0[xX][0-9a-fA-F]{1,8}", x) or int(x, 16) > 0x1FFFFFFF for x in value):
            raise ValueError("target CAN IDs must be 29-bit hexadecimal strings")
        normalized = [f"0x{int(x, 16):03X}" for x in value]
        if len(normalized) != len(set(normalized)):
            raise ValueError("duplicate target CAN IDs")
        return normalized

    @model_validator(mode="after")
    def consistent(self):
        if self.alert:
            if self.attack_type == AttackType.NORMAL or self.severity == "none" or not self.anomalous_frame_indices or not self.target_can_ids:
                raise ValueError("an alert requires attack type, severity and localization")
        elif self.attack_type != AttackType.NORMAL or self.severity != "none" or self.anomalous_frame_indices or self.target_can_ids:
            raise ValueError("normal output cannot contain attack localization")
        return self

    @classmethod
    def from_llm_output(cls, text: str):
        """Scan JSON objects, respecting escaped quotes/braces; never eval text."""
        def unique_object(pairs):
            obj = {}
            for key, value in pairs:
                if key in obj:
                    raise ValueError(f"duplicate JSON key: {key}")
                obj[key] = value
            return obj

        decoder = json.JSONDecoder(object_pairs_hook=unique_object)
        for match in re.finditer(r"\{", text):
            try:
                obj, _ = decoder.raw_decode(text, match.start())
                return cls.model_validate(obj)
            except ValueError:
                continue
        raise ValueError("no valid AlertOutput JSON object found")

    parse_llm_output = from_llm_output
