"""Frozen, prefix-only, label-independent per-vehicle baseline statistics."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class IDStatistics:
    mean_dt: float = 0.0
    std_dt: float = 0.0
    constant_zero_mask: int = 0
    constant_one_mask: int = 0
    freq_hz: float = 0.0
    count: int = 0
    counter_byte: int | None = None
    counter_shift: int = 0

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in (self.mean_dt, self.std_dt, self.freq_hz)):
            raise ValueError("invalid calibration period/frequency")
        if not 0 <= self.constant_zero_mask < 1 << 64 or not 0 <= self.constant_one_mask < 1 << 64:
            raise ValueError("constant masks must be uint64")
        if self.constant_zero_mask & self.constant_one_mask or self.count < 0:
            raise ValueError("inconsistent calibration masks/count")
        if self.counter_byte is not None and not 0 <= self.counter_byte < 8 or self.counter_shift not in (0, 4):
            raise ValueError("invalid counter nibble")


class OnlineVehicleCalibrator:
    """Fit once to a caller-supplied known-normal, unlabeled session preamble.

    This class intentionally never reads attack labels: normality must be
    guaranteed by collection provenance. If unavailable, use uncalibrated().
    No online adaptation on evaluation traffic is provided. A prefix boundary
    frame is read only to stop iteration; its ID/payload never enter statistics.
    """
    def __init__(self, duration_sec=5.0, *, uncalibrated=False):
        if not math.isfinite(duration_sec) or duration_sec <= 0:
            raise ValueError("duration_sec must be positive and finite")
        self.duration_sec = float(duration_sec)
        self.stats: dict[int, IDStatistics] = {}
        self.mode = "uncalibrated_cold_start"
        self._frozen = bool(uncalibrated)

    @classmethod
    def uncalibrated(cls):
        return cls(uncalibrated=True)

    def fit(self, frames):
        if self._frozen:
            raise RuntimeError("calibrator is frozen; create a new one for a new preamble")
        # Online moments and bitwise AND masks: O(number of IDs), not O(frames).
        accum = {}
        start = None
        for frame in frames:
            t = frame.timestamp
            if start is None:
                start = t
            if t >= start + self.duration_sec:
                break
            if t < start:
                raise ValueError("preamble precedes session origin")
            key = frame.arbitration_id
            data = b"" if frame.is_remote_frame else frame.data
            valid = (1 << (8 * len(data))) - 1
            value = int.from_bytes(data, "little")
            if key not in accum:
                accum[key] = dict(count=0, n=0, mean=0., m2=0., last=t,
                                  zero=(1 << 64) - 1, one=(1 << 64) - 1,
                                  prev=b"", counter_hits=np.zeros((8, 2), dtype=int),
                                  counter_total=np.zeros((8, 2), dtype=int))
            a = accum[key]
            if a["count"]:
                dt = float(np.clip(t - a["last"], 0, 10))
                a["n"] += 1
                delta = dt - a["mean"]
                a["mean"] += delta / a["n"]
                a["m2"] += delta * (dt - a["mean"])
                for b in range(min(len(data), len(a["prev"]))):
                    for nibble, shift in enumerate((0, 4)):
                        a["counter_total"][b, nibble] += 1
                        a["counter_hits"][b, nibble] += (((data[b] >> shift) - (a["prev"][b] >> shift)) % 16 == 1)
            a["zero"] &= ~value & valid
            a["one"] &= value & valid
            a["last"], a["prev"] = t, data
            a["count"] += 1
        for key, a in accum.items():
            candidate = np.argwhere((a["counter_total"] >= 4) & (a["counter_hits"] == a["counter_total"]))
            b, shift = (int(candidate[0, 0]), int(candidate[0, 1]) * 4) if len(candidate) else (None, 0)
            self.stats[key] = IDStatistics(a["mean"], math.sqrt(max(0, a["m2"] / max(1, a["n"]))),
                a["zero"], a["one"], 1 / a["mean"] if a["mean"] > 0 else 0., a["count"], b, shift)
        self.mode = "calibrated" if self.stats else "uncalibrated_cold_start"
        self._frozen = True
        return self

    def get(self, can_id):
        return self.stats.get(int(can_id), IDStatistics())

    def copy(self):
        return deepcopy(self)

    def to_json(self, path=None):
        text = json.dumps({"version": 1, "duration_sec": self.duration_sec, "mode": self.mode,
                           "stats": {str(k): asdict(v) for k, v in self.stats.items()}}, sort_keys=True, allow_nan=False)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, source):
        text = str(source) if str(source).lstrip().startswith("{") else Path(source).read_text(encoding="utf-8")
        obj = json.loads(text)
        if obj["version"] != 1 or obj["mode"] not in ("calibrated", "uncalibrated_cold_start"):
            raise ValueError("unsupported calibration format")
        result = cls(obj["duration_sec"])
        result.stats = {int(k): IDStatistics(**v) for k, v in obj["stats"].items()}
        if any(not 0 <= k <= 0x1FFFFFFF for k in result.stats):
            raise ValueError("invalid calibration CAN ID")
        if (obj["mode"] == "calibrated") != bool(result.stats):
            raise ValueError("calibration mode and statistics disagree")
        result.mode, result._frozen = obj["mode"], True
        return result
