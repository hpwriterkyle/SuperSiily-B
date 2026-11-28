"""Protocol-aware, reproducible counterfactuals with synchronized supervision.

Insertion twins retain the first W chronological frames after injection, dropping
the tail to keep W<=64. source_indices maps every retained original frame; -1
marks injected frames. Delayed legitimate DoS victims keep NORMAL labels.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

import numpy as np

from ..schema import AlertOutput, AttackType, CANFrame, CANWindow
from ..features.calibrator import OnlineVehicleCalibrator
from .parsers import payload_checksum


def _map_hex_text(text, id_map):
    return re.sub(r"\b0[xX][0-9a-fA-F]{1,8}\b",
                  lambda m: f"0x{id_map.get(int(m[0], 16), int(m[0], 16)):03X}", text)


class SyncedIDPermutation:
    """Injective remapping on the union of window, history, calibration and DBC IDs.

    Standard UDS IDs remain fixed (preserves request/response semantics); 0 maps
    to 0 with p=.5 or 1..15 otherwise. Ordinary standard IDs map into 0x10..7CF.
    Extended IDs remain extended and use the 29-bit range. apply() defaults to
    the specified training probability; force=True is useful for audits.
    """
    def __init__(self, probability=0.65, seed=None):
        if not 0 <= probability <= 1:
            raise ValueError("invalid permutation probability")
        self.probability, self.rng = probability, np.random.default_rng(seed)

    def apply(self, window, calibrator, *, force=False):
        out, calibration = window.copy(), calibrator.copy()
        keys = set(map(int, window.arbitration_ids)) | set(calibrator.stats) | set(window.prev_ts_by_id) | set(window.prev_payload_by_id) | set(window.dbc_messages)
        if window.annotation:
            keys.update(int(k, 16) for k in window.annotation.target_can_ids)
        mapping = {k: k for k in sorted(keys)}
        if force or self.rng.random() < self.probability:
            ordinary = [k for k in sorted(keys) if k <= 0x7FF and k != 0 and k != 0x7DF and not 0x7E0 <= k <= 0x7EF]
            pool = (np.arange(0x10, 0x7D0) if len(ordinary) <= 0x7D0 - 0x10 else
                    np.array([i for i in range(1, 0x800) if i != 0x7DF and not 0x7E0 <= i <= 0x7EF]))
            targets = self.rng.choice(pool, len(ordinary), replace=False)
            mapping.update(zip(ordinary, map(int, targets)))
            if 0 in mapping:
                free_low = [i for i in range(1, 16) if i not in set(map(int, targets))]
                mapping[0] = 0 if not free_low or self.rng.random() < .5 else int(self.rng.choice(free_low))
            used = set(mapping[k] for k in keys if k <= 0x7FF)
            for key in sorted(k for k in keys if k > 0x7FF):
                candidate = int(self.rng.integers(0x800, 0x20000000))
                while candidate in used:
                    candidate = int(self.rng.integers(0x800, 0x20000000))
                mapping[key] = candidate
                used.add(candidate)
        out.arbitration_ids = np.array([mapping[int(k)] for k in window.arbitration_ids], dtype=np.int64)
        out.prev_ts_by_id = {mapping[k]: v for k, v in window.prev_ts_by_id.items()}
        out.prev_payload_by_id = {mapping[k]: v for k, v in window.prev_payload_by_id.items()}
        calibration.stats = {mapping[k]: v for k, v in calibrator.stats.items()}
        out.dbc_messages = {mapping[k]: replace(v, arbitration_id=mapping[k]) for k, v in out.dbc_messages.items()}
        if out.annotation:
            obj = out.annotation.model_dump()
            obj["target_can_ids"] = [f"0x{mapping[int(k, 16)]:03X}" for k in obj["target_can_ids"]]
            obj["forensic_summary"] = _map_hex_text(obj["forensic_summary"], mapping)
            out.annotation = AlertOutput.model_validate(obj)
        return out, calibration, mapping

    __call__ = apply


class ClockRateScaling:
    def __init__(self, probability=0.5, scale_range=(0.75, 1.35), seed=None):
        if not 0 <= probability <= 1 or not 0 < scale_range[0] <= scale_range[1] or not np.isfinite(scale_range).all():
            raise ValueError("invalid clock scaling parameters")
        self.probability, self.scale_range, self.rng = probability, scale_range, np.random.default_rng(seed)

    def apply(self, window, calibrator, *, factor=None, force=False):
        factor = (float(self.rng.uniform(*self.scale_range)) if force or self.rng.random() < self.probability else 1.) if factor is None else float(factor)
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError("clock scale must be finite and positive")
        out, calibration = window.copy(), calibrator.copy()
        out.timestamps *= factor
        out.prev_ts_by_id = {k: v * factor for k, v in out.prev_ts_by_id.items()}
        calibration.duration_sec *= factor
        calibration.stats = {k: replace(v, mean_dt=v.mean_dt * factor, std_dt=v.std_dt * factor, freq_hz=v.freq_hz / factor)
                             for k, v in calibration.stats.items()}
        if out.annotation:
            # Only explicit millisecond descriptions are rewritten; frame numbers,
            # CAN IDs and other quantitative evidence are not time measurements.
            obj = out.annotation.model_dump()
            obj["forensic_summary"] = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(ms|毫秒)",
                lambda m: f"{float(m[1]) * factor:g}{m[2]}", obj["forensic_summary"])
            out.annotation = AlertOutput.model_validate(obj)
        return out, calibration, factor

    __call__ = apply


@dataclass(frozen=True)
class PayloadLayout:
    """Explicit signal semantics, defaulting to the synthetic vehicle layout.

    Supply a per-ID layout for real vehicles; byte offsets are not universal.
    signal_rate_limit is raw 16-bit units/second (convert physical units via DBC).
    """
    signal_offset: int = 0
    counter_byte: int = 6
    counter_shift: int = 0
    checksum_byte: int = 7
    checksum_kind: str = "auto"
    signal_rate_limit: float = 8000.

    def __post_init__(self):
        if not 0 <= self.signal_offset <= 6 or not 0 <= self.counter_byte < 8 or self.counter_shift not in (0, 4):
            raise ValueError("invalid signal/counter layout")
        if self.checksum_byte != 7 or self.checksum_kind not in ("auto", "xor", "crc8"):
            raise ValueError("supported checksums occupy byte 7")
        if self.counter_byte in (self.signal_offset, self.signal_offset + 1, 7) or self.signal_offset + 1 == 7:
            raise ValueError("signal/counter/checksum overlap")
        if not np.isfinite(self.signal_rate_limit) or self.signal_rate_limit <= 0:
            raise ValueError("signal rate limit must be finite and positive")


def _normal_window(window):
    if not 2 <= len(window) <= 64 or window.is_attack.any():
        raise ValueError("twins require a normal 2..64 frame window")
    if np.any(np.diff(window.timestamps) < 0):
        raise ValueError("injection requires chronological source frames")


def _finish(original, frames, indices, summary):
    ordered = sorted(zip(frames, indices), key=lambda pair: pair[0].timestamp)[:len(original)]
    out = CANWindow.from_frames([f for f, _ in ordered], source_indices=[i for _, i in ordered],
                               prev_ts_by_id=original.prev_ts_by_id, prev_payload_by_id=original.prev_payload_by_id)
    out.dbc_messages = original.copy().dbc_messages
    abnormal = np.flatnonzero(out.is_attack).tolist()
    attack_types = {f.attack_type for f in out if f.is_attack}
    out.annotation = AlertOutput(alert=bool(abnormal), severity="high" if abnormal else "none",
        attack_type=next(iter(attack_types)) if abnormal else AttackType.NORMAL,
        confidence=1., anomalous_frame_indices=abnormal,
        target_can_ids=[f"0x{k:03X}" for k in sorted(set(map(int, out.arbitration_ids[out.is_attack])))],
        forensic_summary=summary)
    return out


class CounterfactualTwinEngine:
    attack_types = {"A1": AttackType.SPOOFING, "A2": AttackType.DOS, "A3": AttackType.FUZZY,
                    "A4": AttackType.REPLAY, "A5": AttackType.MASQUERADE}

    def __init__(self, seed=None, layouts=None):
        self.rng = np.random.default_rng(seed)
        self.layouts = layouts or {}

    def generate(self, window, attack="A1", *, calibrator=None, n_edits=1):
        """1..6 edited/injected frames; A2 reserves budget for legitimate delay.

        A1 requires a repeated periodic ID; A4 requires an observable counter.
        Unsupported inputs raise instead of silently fabricating another attack.
        """
        _normal_window(window)
        if attack not in self.attack_types or not 1 <= n_edits <= 6:
            raise ValueError("expected A1..A5 and n_edits in 1..6")
        frames, indices = list(window), window.source_indices.tolist()
        kind = self.attack_types[attack]
        groups = {int(k): np.flatnonzero(window.arbitration_ids == k).tolist() for k in np.unique(window.arbitration_ids)}
        if attack == "A1":
            pairs = [(a, b) for positions in groups.values() for a, b in zip(positions, positions[1:])
                     if b < len(window) - n_edits and frames[b].timestamp > frames[a].timestamp]
            if not pairs:
                raise ValueError("A1 needs a periodic ID and room for injection")
            a, b = pairs[int(self.rng.integers(len(pairs)))]
            period = frames[b].timestamp - frames[a].timestamp
            offsets = np.sort(self.rng.uniform(.05, .45, n_edits)) * period
            for delta in offsets:
                frames.append(replace(frames[a], timestamp=frames[a].timestamp + float(delta), is_attack=True, attack_type=kind))
                indices.append(-1)
            summary = f"Phase-split injection between legitimate frames for 0x{frames[a].arbitration_id:03X}."
        elif attack == "A2":
            # At most 3 injections plus <=3 delayed survivors, total edit budget <=6.
            count = min(n_edits, 3)
            start = max(0, len(window) - count - 2)
            spacing = float(self.rng.uniform(.0001, .0005))
            origin = frames[start].timestamp
            delay = count * spacing
            for i in range(start, len(window)):
                frames[i] = replace(frames[i], timestamp=frames[i].timestamp + delay)
            for j in range(count):
                frames.append(CANFrame(origin + j * spacing, 0, 8, bytes(8), is_attack=True, attack_type=kind))
                indices.append(-1)
            summary = "Priority 0x000 burst delayed legitimate arbitration; only injected frames are malicious."
        elif attack == "A3":
            candidates = [i for i, f in enumerate(frames) if f.dlc and not f.is_remote_frame]
            if not candidates:
                raise ValueError("A3 needs data frames")
            for i in self.rng.choice(candidates, min(n_edits, len(candidates)), replace=False):
                f = frames[i]
                stats = calibrator.get(f.arbitration_id) if calibrator else None
                mask = (stats.constant_zero_mask | stats.constant_one_mask) if stats else 0
                if not mask:
                    payloads = [frames[j].data for j in groups[f.arbitration_id] if not frames[j].is_remote_frame]
                    valid = (1 << (8 * min(map(len, payloads)))) - 1
                    one, zero = valid, valid
                    for p in payloads:
                        value = int.from_bytes(p, "little")
                        one &= value
                        zero &= ~value
                    mask = one | zero
                mask &= (1 << (f.dlc * 8)) - 1
                data = bytearray(self.rng.integers(0, 256, f.dlc, dtype=np.uint8).tobytes())
                if mask:
                    bit = (mask & -mask).bit_length() - 1
                    data[bit // 8] = (data[bit // 8] & ~(1 << (bit % 8))) | ((~f.data[bit // 8]) & (1 << (bit % 8)))
                    key = f.arbitration_id
                else:
                    available = sorted(set(range(0x10, 0x7D0)) - set(groups))
                    if not available:
                        raise ValueError("no constant bits or unseen standard ID available")
                    key = int(self.rng.choice(available))
                frames[i] = replace(f, arbitration_id=key, data=bytes(data), is_attack=True, attack_type=kind)
            summary = "Fuzzing breaks reserved bits or introduces an unseen ID with random payload."
        elif attack == "A4":
            candidates = []
            for key, positions in groups.items():
                stats = calibrator.get(key) if calibrator else None
                layout = self.layouts.get(key, PayloadLayout())
                byte = stats.counter_byte if stats and stats.counter_byte is not None else layout.counter_byte
                shift = stats.counter_shift if stats and stats.counter_byte is not None else layout.counter_shift
                for a, b in zip(positions, positions[1:]):
                    if not frames[a].is_remote_frame and not frames[b].is_remote_frame and min(frames[a].dlc, frames[b].dlc) > byte:
                        if ((frames[b].data[byte] >> shift) - (frames[a].data[byte] >> shift)) % 16 == 1:
                            candidates.append((a, b))
            if not candidates:
                raise ValueError("A4 requires a known/inferred incrementing counter")
            chosen, occupied = [], set()
            for c in self.rng.permutation(len(candidates)):
                a, b = candidates[int(c)]
                if a in occupied or b in occupied:
                    continue
                chosen.append((a, b))
                occupied.update((a, b))
                if len(chosen) == n_edits:
                    break
            # Non-adjacent edits avoid turning consecutive replays back into a
            # seemingly valid +1 counter sequence.
            for a, b in chosen:
                frames[b] = replace(frames[b], dlc=window[a].dlc, data=window[a].data, is_attack=True, attack_type=kind)
            summary = "Historical payload replay repeats an alive counter instead of incrementing modulo 16."
        else:  # A5: EXACT timestamp/ID/frame-count preservation.
            candidates = []
            for key, positions in groups.items():
                layout = self.layouts.get(key, PayloadLayout())
                offset = layout.signal_offset
                for a, b in zip(positions, positions[1:]):
                    if frames[a].is_remote_frame or frames[b].is_remote_frame or min(frames[a].dlc, frames[b].dlc) < offset + 2:
                        continue
                    previous = int.from_bytes(frames[a].data[offset:offset + 2], "little")
                    target = 65535 if previous < 32768 else 0
                    dt = frames[b].timestamp - frames[a].timestamp
                    if abs(target - previous) > layout.signal_rate_limit * dt and frames[b].data[offset:offset + 2] != target.to_bytes(2, "little"):
                        candidates.append((a, b, target))
            if not candidates:
                raise ValueError("A5 requires an observable 16-bit signal rate violation")
            chosen, occupied = [], set()
            for c in self.rng.permutation(len(candidates)):
                a, b, target = candidates[int(c)]
                if a in occupied or b in occupied:
                    continue
                chosen.append((b, target))
                occupied.update((a, b))
                if len(chosen) == n_edits:
                    break
            for i, target in chosen:
                f = frames[i]
                layout = self.layouts.get(f.arbitration_id, PayloadLayout())
                offset = layout.signal_offset
                data = bytearray(f.data)
                data[offset:offset + 2] = target.to_bytes(2, "little")
                if len(data) == 8:
                    try:
                        checksum = _checksum_kind([window[j] for j in groups[f.arbitration_id]], layout)
                    except ValueError:
                        # Unknown real-vehicle checksums stay untouched; known
                        # layouts retain a valid checksum for a stealthier twin.
                        checksum = None
                    if checksum is not None:
                        data[7] = payload_checksum(data[:7], checksum)
                frames[i] = replace(f, data=bytes(data), is_attack=True, attack_type=kind)
            summary = "In-period masquerade changes a physical signal abruptly while preserving all timestamps."
        return _finish(window, frames, indices, summary)

    def generate_all(self, window, *, calibrator=None):
        return {name: self.generate(window, name, calibrator=calibrator) for name in self.attack_types}

    __call__ = generate


def _checksum_kind(frames, layout):
    candidates = ("xor", "crc8") if layout.checksum_kind == "auto" else (layout.checksum_kind,)
    for kind in candidates:
        if all(len(f.data) == 8 and payload_checksum(f.data[:7], kind) == f.data[7] for f in frames):
            return kind
    raise ValueError("unknown/invalid checksum; supply a valid vehicle payload layout")


class HardBenignTransientTwin:
    def __init__(self, seed=None, layouts=None):
        self.rng, self.layouts = np.random.default_rng(seed), layouts or {}

    def generate(self, window, *, calibrator=None, acceleration=True, add_uds=True, rate=None):
        """Legal bounded ramp plus optional ISO-TP single-frame UDS 0x22 exchange.

        Existing ECU timestamps, reserved bits and counter nibbles are retained.
        Input counters/checksums must already be legal under the supplied layout.
        Constant masks constrain the ramp; if a candidate violates them, retain
        the previous ramp value. No inferred attack labels are used as features.
        """
        _normal_window(window)
        frames = list(window)
        for key in np.unique(window.arbitration_ids):
            key = int(key)
            positions = np.flatnonzero(window.arbitration_ids == key).tolist()
            if key == 0x7DF or 0x7E0 <= key <= 0x7EF:
                continue
            layout = self.layouts.get(key, PayloadLayout())
            originals = [window[i] for i in positions]
            kind = _checksum_kind(originals, layout)
            offset, byte, shift = layout.signal_offset, layout.counter_byte, layout.counter_shift
            if any(((b.data[byte] >> shift) - (a.data[byte] >> shift)) % 16 != 1 for a, b in zip(originals, originals[1:])):
                raise ValueError("normal twin input has a discontinuous counter")
            speed = .75 * layout.signal_rate_limit if rate is None else abs(float(rate))
            if not np.isfinite(speed) or speed > layout.signal_rate_limit:
                raise ValueError("ramp exceeds vehicle dynamics limit")
            speed *= 1 if acceleration else -1
            previous = int.from_bytes(originals[0].data[offset:offset + 2], "little")
            previous_ts = originals[0].timestamp
            stats = calibrator.get(key) if calibrator else None
            for i in positions[1:]:
                f = frames[i]
                dt = f.timestamp - previous_ts
                candidate = int(np.clip(previous + np.trunc(speed * dt), 0, 65535))
                data = bytearray(f.data)
                data[offset:offset + 2] = candidate.to_bytes(2, "little")
                data[7] = payload_checksum(data[:7], kind)
                if stats:
                    value = int.from_bytes(data, "little")
                    if value & stats.constant_zero_mask or ~value & stats.constant_one_mask:
                        # Try a flat, physically legal continuation before falling
                        # back to the untouched frame (which is checked below).
                        data[offset:offset + 2] = previous.to_bytes(2, "little")
                        data[7] = payload_checksum(data[:7], kind)
                        value = int.from_bytes(data, "little")
                        if value & stats.constant_zero_mask or ~value & stats.constant_one_mask:
                            data = bytearray(f.data)
                current = int.from_bytes(data[offset:offset + 2], "little")
                if abs(current - previous) > layout.signal_rate_limit * dt + 1:
                    raise ValueError("constant-mask constraints conflict with legal physical ramp")
                frames[i] = replace(f, data=bytes(data))
                previous, previous_ts = current, f.timestamp
        indices = window.source_indices.tolist()
        if add_uds:
            if len(window) < 4 or window.timestamps[-3] <= window.timestamps[0]:
                raise ValueError("not enough room for a diagnostic exchange")
            origin = float(window.timestamps[0])
            interval = float(window.timestamps[-3] - origin) / 3
            # ReadDataByIdentifier F186 = active diagnostic session, one byte.
            frames += [CANFrame(origin + interval, 0x7DF, 8, bytes.fromhex("03 22 F1 86 00 00 00 00")),
                       CANFrame(origin + 2 * interval, 0x7E8, 8, bytes.fromhex("04 62 F1 86 01 00 00 00"))]
            indices += [-1, -1]
        return _finish(window, frames, indices, "Normal bounded physical ramp; alive counters and checksums remain valid; legal UDS diagnostic exchange.")

    __call__ = generate
