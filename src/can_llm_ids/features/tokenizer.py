"""Dual-view NumPy encoding; raw CAN IDs are relation keys, never vocabulary IDs."""
from __future__ import annotations

import numpy as np

from ..schema import CANWindow
from .calibrator import OnlineVehicleCalibrator


FEATURE_NAMES = (
    "log_dt", "dt_zscore", "has_prev_same_id", "log_dt_id", "r_id", "z_id",
    "arbitration_priority", "ide", "rtr", "uds", "hamming_distance",
    *(f"byte_diff_{k}" for k in range(8)),
    "constant_bit_violation", "counter_violation", "payload_entropy",
)
FEATURE_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}


class CANFrameTokenizer:
    feature_names = FEATURE_NAMES
    feature_index = FEATURE_INDEX
    D_CONT = len(FEATURE_NAMES)

    def __init__(self, calibrator=None, window_size=64):
        if not 1 <= window_size <= 64:
            raise ValueError("window_size must be 1..64")
        self.calibrator = calibrator if calibrator is not None else OnlineVehicleCalibrator.uncalibrated()
        self.window_size = window_size

    def encode_window(self, window, *, prev_ts_by_id=None, prev_payload_by_id=None):
        """Return fixed-size arrays. Supplied predecessor dicts are read-only.

        Byte deltas are |current-previous|/255; Hamming distance divides by
        shared valid bits. Payload bits are LSB-first within each byte, matching
        little-endian uint64 calibration masks. Entropy is in bits (0..3).
        dt_zscore standardizes clipped global intervals, over real frames only.
        Relative timestamps are monotonized and clipped to float32's finite range.
        """
        w = window if isinstance(window, CANWindow) else CANWindow.from_frames(window)
        n, size = len(w), self.window_size
        if n > size:
            raise ValueError("window exceeds configured size; split before encoding")
        cont_feats = np.zeros((size, self.D_CONT), dtype=np.float32)
        output = dict(
            cont_feats=cont_feats, id_nibbles=np.zeros((size, 8), dtype=np.int64),
            local_slot_id=np.zeros(size, dtype=np.int64), dlc=np.zeros(size, dtype=np.int64),
            payload_bytes=np.full((size, 8), 256, dtype=np.int64),
            payload_bits=np.zeros((size, 64), dtype=np.float32),
            timestamps=np.zeros(size, dtype=np.float32), raw_can_ids=np.full(size, -1, dtype=np.int64),
            frame_mask=np.arange(size) < n,
        )
        if n:
            dt = np.clip(np.diff(w.timestamps, prepend=w.timestamps[0]), 0, 10)
            cont_feats[:n, 0] = np.log10(dt + 1e-5)
            cont_feats[:n, 1] = (dt - dt.mean()) / max(float(dt.std()), 1e-4)
            output["timestamps"][:n] = np.clip(np.maximum.accumulate(w.timestamps) - w.timestamps[0], 0, np.finfo(np.float32).max)
            output["raw_can_ids"][:n] = w.arbitration_ids
            output["id_nibbles"][:n] = (w.arbitration_ids[:, None] >> np.arange(28, -1, -4)) & 15
            output["dlc"][:n] = w.dlc
            valid = (np.arange(8) < w.dlc[:, None]) & ~w.is_remote_frame[:, None]
            # Explicit promotion is required for NumPy 2 weak scalar casting:
            # np.where(bool, uint8, 256) can otherwise wrap PAD to zero.
            output["payload_bytes"][:n] = np.where(valid, w.payload.astype(np.int64), 256)
            output["payload_bits"][:n] = np.unpackbits(np.where(valid, w.payload, 0).astype(np.uint8), axis=1, bitorder="little")
        ts_cache = dict(w.prev_ts_by_id if prev_ts_by_id is None else prev_ts_by_id)
        data_cache = dict(w.prev_payload_by_id if prev_payload_by_id is None else prev_payload_by_id)
        slots = {}
        for i in range(n):
            key, t = int(w.arbitration_ids[i]), float(w.timestamps[i])
            row = cont_feats[i]
            output["local_slot_id"][i] = slots.setdefault(key, len(slots))
            stats = self.calibrator.get(key)
            has_prev = key in ts_cache
            dt_id = float(np.clip(t - ts_cache[key], 0, 10)) if has_prev else 0.0
            row[2], row[3] = has_prev, np.log10(dt_id + 1e-5)
            if has_prev and stats.count >= 2:
                row[4] = np.clip(np.log10((dt_id + 1e-5) / (stats.mean_dt + 1e-5)), -6, 6)
                row[5] = np.clip((dt_id - stats.mean_dt) / max(stats.std_dt, .05 * stats.mean_dt, 1e-4), -15, 15)
            # Lower numeric arbitration field wins; extended IDs use their full
            # 29-bit normalized field, with IDE separately available to the model.
            row[6] = 1.0 - key / (0x1FFFFFFF if w.is_extended_id[i] else 0x7FF)
            row[7:10] = (w.is_extended_id[i], w.is_remote_frame[i],
                          not w.is_extended_id[i] and (key == 0x7DF or 0x7E0 <= key <= 0x7EF))
            data = b"" if w.is_remote_frame[i] else w.payload[i, :w.dlc[i]].tobytes()
            previous = data_cache.get(key, b"") if has_prev else b""
            shared = min(len(data), len(previous))
            if shared:
                current_bytes = np.frombuffer(data[:shared], dtype=np.uint8)
                prev_bytes = np.frombuffer(previous[:shared], dtype=np.uint8)
                row[10] = sum(int(x).bit_count() for x in np.bitwise_xor(current_bytes, prev_bytes)) / (8 * shared)
                row[11:11 + shared] = np.abs(current_bytes.astype(np.int16) - prev_bytes.astype(np.int16)) / 255
                b, shift = stats.counter_byte, stats.counter_shift
                if b is not None and b < shared:
                    row[20] = (((data[b] >> shift) - (previous[b] >> shift)) % 16 != 1)
            if data:
                value = int.from_bytes(data, "little")
                valid_mask = (1 << (8 * len(data))) - 1
                zero, one = stats.constant_zero_mask & valid_mask, stats.constant_one_mask & valid_mask
                row[19] = ((value & zero) | (~value & one)).bit_count() / max(1, (zero | one).bit_count())
                counts = np.unique(np.frombuffer(data, dtype=np.uint8), return_counts=True)[1]
                p = counts / len(data)
                row[21] = -np.sum(p * np.log2(p))
            ts_cache[key], data_cache[key] = t, data
        assert np.isfinite(cont_feats).all()
        return output

    __call__ = encode_window
