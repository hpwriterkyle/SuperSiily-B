"""Split raw sessions BEFORE windowing. Never carry caches across split/session boundaries."""
from __future__ import annotations

import numpy as np

from ..schema import CANWindow


def split_session_chronologically(frames, train_ratio=0.7, val_ratio=0.15, guard_gap_frames=64):
    """Contiguous acquisition-order blocks; discard a gap after each boundary.

    Ratios refer to raw frame counts, before dropping gaps. Acquisition order
    is retained (including minor timestamp jitter); no sorting across cuts.
    """
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1):
        raise ValueError("train/val/test ratios must be positive and sum to one")
    if not isinstance(guard_gap_frames, int) or guard_gap_frames < 64:
        raise ValueError("guard gap must be at least W=64 frames")
    a, b = int(len(frames) * train_ratio), int(len(frames) * (train_ratio + val_ratio))
    return {"train": frames[:a], "val": frames[min(a + guard_gap_frames, b):b],
            "test": frames[min(b + guard_gap_frames, len(frames)):]}


def build_lovo_splits(vehicle_sessions, held_out_vehicle, *, train_ratio=0.85, guard_gap_frames=64):
    """Keep per-vehicle sequences separate: train/val on seen cars, test only held-out.

    Return {split: {vehicle: frames}} so downstream windowing cannot accidentally
    cross vehicle boundaries. Calibrate each evaluation session independently.
    """
    if held_out_vehicle not in vehicle_sessions:
        raise KeyError(held_out_vehicle)
    if len(vehicle_sessions) < 2 or not 0 < train_ratio < 1 or guard_gap_frames < 64:
        raise ValueError("LOVO needs >=2 vehicles, a valid ratio and >=64-frame guard")
    result = {"train": {}, "val": {}, "test": {held_out_vehicle: vehicle_sessions[held_out_vehicle]}}
    for vehicle, frames in vehicle_sessions.items():
        if vehicle == held_out_vehicle:
            continue
        boundary = int(len(frames) * train_ratio)
        result["train"][vehicle] = frames[:boundary]
        result["val"][vehicle] = frames[min(boundary + guard_gap_frames, len(frames)):]
    return result


def extract_sliding_windows(frames, window_size=64, stride=32, *, prev_ts_by_id=None,
                            prev_payload_by_id=None, training=False, cold_start_prob=0.25,
                            seed=None, include_partial=False, source_offset=0):
    """Yield array views with snapshots of strictly preceding history.

    External dictionaries are updated only with consumed history and, on full
    exhaustion, the session tail. Overlapping windows never advance the cache
    to their own end before constructing the next window. Training dropout
    clears each window's snapshot, not the chronological session cache.
    Caller owns session boundaries and must use fresh dictionaries there.
    """
    if not 1 <= window_size <= 64 or stride < 1 or not 0 <= cold_start_prob <= 1:
        raise ValueError("invalid window, stride or cold-start probability")
    ts_cache = {} if prev_ts_by_id is None else prev_ts_by_id
    payload_cache = {} if prev_payload_by_id is None else prev_payload_by_id
    session = frames if isinstance(frames, CANWindow) else CANWindow.from_frames(
        frames, source_indices=np.arange(source_offset, source_offset + len(frames)))
    rng = np.random.default_rng(seed)
    cursor = 0

    def advance(stop):
        nonlocal cursor
        while cursor < stop:
            key = int(session.arbitration_ids[cursor])
            ts_cache[key] = float(session.timestamps[cursor])
            payload_cache[key] = b"" if session.is_remote_frame[cursor] else session.payload[cursor, :session.dlc[cursor]].tobytes()
            cursor += 1

    for start in range(0, len(session), stride):
        end = min(start + window_size, len(session))
        if end - start < window_size and not include_partial:
            break
        advance(start)
        window = session[start:end]
        if not (training and rng.random() < cold_start_prob):
            window.prev_ts_by_id = ts_cache.copy()
            window.prev_payload_by_id = payload_cache.copy()
        yield window
    advance(len(session))
