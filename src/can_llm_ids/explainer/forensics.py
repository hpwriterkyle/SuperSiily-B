"""Deterministic teacher-only evidence. Statistical roles are hypotheses, not DBCs.

No fitted state is updated here. Labels are read only when attaching teacher
localization, never when calculating observed protocol evidence.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math

import numpy as np

from ..schema import AlertOutput, AttackType, CANWindow, DBCMessageSpec, SignalSpec
from ..features.calibrator import OnlineVehicleCalibrator
from ..data.parsers import payload_checksum


def hex_id(key):
    return f"0x{int(key):03X}"


def _finite(value):
    # Finite inputs can still overflow subtraction/division at IEEE extremes.
    return float(np.clip(np.nan_to_num(value, nan=0., posinf=1e30, neginf=-1e30), -1e30, 1e30))


def _entropy(values):
    if not len(values):
        return 0.
    counts = np.unique(values, return_counts=True)[1]
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def _trend(values):
    delta = np.diff(np.asarray(values, dtype=float))
    if not len(delta) or not np.any(delta):
        return "steady"
    typical = float(np.median(np.abs(delta)))
    if len(delta) >= 3 and np.max(np.abs(delta)) > max(8., 8 * typical):
        return "abrupt_step"
    if np.all(delta >= 0):
        return "rising"
    if np.all(delta <= 0):
        return "falling"
    return "oscillating"


@dataclass
class WindowFactGraph:
    num_frames: int
    duration_ms: float
    frame_rate_hz: float | None
    bus_load_pct: float | None
    active_can_ids: list[str]
    dominant_can_ids: list[str]
    id_statistics: dict[str, dict]
    frame_facts: list[dict]
    uds_sessions: list[dict]
    dbc_signals: list[dict]
    anomalous_frame_indices: list[int]
    target_can_ids: list[str]
    attack_type: AttackType
    severity: str
    clusters: list[dict]
    calibration_mode: str

    def to_dict(self):
        return asdict(self)

    def to_json(self):
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)

    def alert_output(self, summary="Teacher localization; inspect measured evidence."):
        return AlertOutput(alert=bool(self.anomalous_frame_indices), severity=self.severity,
                           attack_type=self.attack_type, confidence=1.,
                           anomalous_frame_indices=self.anomalous_frame_indices,
                           target_can_ids=self.target_can_ids, forensic_summary=summary)


def synthesize_dbc_for_window(window: CANWindow, *, layouts=None):
    """Static virtual definitions for WP1 synthetic prototypes ONLY.

    Calling this explicitly asserts the prototype layout. Names/units are raw
    synthetic quantities, never invented real-vehicle speed or RPM semantics.
    No values, ranges, labels or per-frame data are learned from the window.
    """
    from ..data.augmentations import PayloadLayout
    result = {}
    for key in sorted(set(map(int, window.arbitration_ids))):
        if key == 0x7DF or 0x7E0 <= key <= 0x7EF:
            continue
        layout = (layouts or {}).get(key, PayloadLayout())
        result[key] = DBCMessageSpec(key, "VirtualECU", 8, [
            SignalSpec("SyntheticSensor", layout.signal_offset * 8, 16, unit="raw_count", minimum=0., maximum=65535.),
            SignalSpec("AliveCounter", layout.counter_byte * 8 + layout.counter_shift, 4, unit="count"),
            SignalSpec("Checksum", 56, 8, unit="code")],
            is_extended_id=bool(window.is_extended_id[window.arbitration_ids == key][0]))
    return result


class GroundTruthExplainer:
    def explain(self, window: CANWindow, calibrator: OnlineVehicleCalibrator | None = None):
        cal = calibrator if calibrator is not None else OnlineVehicleCalibrator.uncalibrated()
        w = window
        if len(w) > 64:
            raise ValueError("teacher localization requires at most 64 frames")
        duration = max(0., _finite(float(w.timestamps.max()) - float(w.timestamps.min()))) if len(w) else 0.
        # Classical CAN estimate: intermission + overhead + data, excluding stuffing.
        bits = sum((67 if f.is_extended_id else 47) + 8 * len(f.data) for f in w)
        groups = {int(k): np.flatnonzero(w.arbitration_ids == k).tolist() for k in np.unique(w.arbitration_ids)}
        id_stats, roles_by_id = {}, {}
        for key, indices in groups.items():
            stats = cal.get(key)
            intervals = [max(0., _finite(float(w.timestamps[b]) - float(w.timestamps[a]))) for a, b in zip(indices, indices[1:])]
            roles = self._roles(w, indices, stats)
            roles_by_id[key] = roles
            id_stats[hex_id(key)] = dict(count=len(indices),
                measured_period_ms=_finite(np.mean(intervals) * 1000) if intervals else None,
                calibrated_period_ms=_finite(stats.mean_dt * 1000) if stats.count >= 2 else None,
                roles=roles, interval_count=len(intervals))
        frames = []
        prev_ts, prev_data = dict(w.prev_ts_by_id), dict(w.prev_payload_by_id)
        for i, frame in enumerate(w):
            key, data, stats = frame.arbitration_id, frame.data, cal.get(frame.arbitration_id)
            has_prev = key in prev_ts
            dt = max(0., _finite(frame.timestamp - prev_ts[key])) if has_prev else None
            baseline = stats.mean_dt if stats.count >= 2 and stats.mean_dt > 0 else None
            r = math.log10((dt + 1e-5) / (baseline + 1e-5)) if dt is not None and baseline else None
            state = "first_occurrence" if not has_prev else "baseline_unavailable" if r is None else (
                "normal" if abs(r) < .08 else "shortened" if r < 0 else "lengthened")
            previous = prev_data.get(key, b"") if has_prev else b""
            valid_mask = (1 << (8 * len(data))) - 1
            value = int.from_bytes(data, "little")
            flips = ((value & stats.constant_zero_mask) | (~value & stats.constant_one_mask)) & valid_mask
            counter_breaks, jumps = [], []
            for role in roles_by_id[key]:
                start, end = role["byte_start"], role["byte_end"]
                if len(data) <= end or len(previous) <= end:
                    continue
                if role["role"] == "rolling_counter":
                    shift, modulus = role["shift"], role["modulus"]
                    if ((data[start] >> shift) - (previous[start] >> shift)) % modulus != 1:
                        counter_breaks.append(dict(byte=start, shift=shift, modulus=modulus))
                if role["role"] == "continuous_sensor":
                    current = int.from_bytes(data[start:end + 1], role.get("byte_order", "little"))
                    old = int.from_bytes(previous[start:end + 1], role.get("byte_order", "little"))
                    change = abs(current - old)
                    if change > max(8., 8 * role["median_abs_delta"]):
                        jumps.append(dict(byte_start=start, byte_end=end, absolute_delta=change,
                                          rate_per_second=_finite(change / dt) if dt and dt > 0 else None))
            checksum_roles = [x for x in roles_by_id[key] if x.get("checksum_kind")]
            checksum_valid = None
            if len(data) == 8 and checksum_roles:
                checksum_valid = payload_checksum(data[:7], checksum_roles[0]["checksum_kind"]) == data[7]
            peers = groups[key]
            rank = peers.index(i)
            a, b = (peers[rank - 1] if rank else None), (peers[rank + 1] if rank + 1 < len(peers) else None)
            split = False
            next_ms = None
            if a is not None and b is not None and baseline:
                left = float(w.timestamps[i] - w.timestamps[a])
                right = float(w.timestamps[b] - w.timestamps[i])
                next_ms = _finite(right * 1000)
                split = 0 < left < baseline * .95 and 0 < right < baseline * .95 and abs((left + right) / baseline - 1) < .08
            frames.append(dict(index=i, can_id=hex_id(key), has_prev_id=has_prev,
                interval_ms=_finite(dt * 1000) if dt is not None else None,
                baseline_period_ms=_finite(baseline * 1000) if baseline else None,
                deviation_pct=_finite((dt / baseline - 1) * 100) if dt is not None and baseline else None,
                r_id=r, period_state=state, phase_split=bool(split), next_interval_ms=next_ms,
                bracket_indices=[a, b] if split else [], constant_bit_flips=flips.bit_count(),
                counter_breaks=counter_breaks, signal_jumps=jumps, checksum_valid=checksum_valid,
                payload_entropy_bits=_entropy(list(data)), high_entropy_payload=_entropy(list(data)) >= 2.75))
            prev_ts[key], prev_data[key] = frame.timestamp, data
        # Only this teacher attachment reads labels. Protocol measurements above
        # are unchanged if labels are changed or removed.
        abnormal = np.flatnonzero(w.is_attack).tolist()
        targets = [hex_id(k) for k in sorted(set(map(int, w.arbitration_ids[w.is_attack])))]
        counts = np.bincount(w.attack_types[w.is_attack].astype(int), minlength=len(AttackType))
        kind = list(AttackType)[int(counts.argmax())] if abnormal else AttackType.NORMAL
        severity = "none" if not abnormal else "critical" if kind == AttackType.DOS else "high" if kind in (AttackType.MASQUERADE, AttackType.SPOOFING) else "medium"
        for fact in frames:
            fact["is_attack"] = bool(w.is_attack[fact["index"]])
            fact["stealth_timing"] = fact["is_attack"] and fact["period_state"] == "normal"
            fact["legal_phase_brackets"] = bool(fact["phase_split"] and
                all(not w.is_attack[j] for j in fact["bracket_indices"]))
        clusters = [dict(can_id=key, frame_indices=[i for i in abnormal if frames[i]["can_id"] == key],
                         constant_bit_flips=sum(frames[i]["constant_bit_flips"] for i in abnormal if frames[i]["can_id"] == key),
                         counter_break_frame_indices=[i for i in abnormal if frames[i]["can_id"] == key and frames[i]["counter_breaks"]],
                         phase_split_frame_indices=[i for i in abnormal if frames[i]["can_id"] == key and frames[i]["legal_phase_brackets"]],
                         signal_jump_frame_indices=[i for i in abnormal if frames[i]["can_id"] == key and frames[i]["signal_jumps"]],
                         high_entropy_frame_indices=[i for i in abnormal if frames[i]["can_id"] == key and frames[i]["high_entropy_payload"]]) for key in targets]
        dominant = sorted(id_stats, key=lambda k: (-id_stats[k]["count"], k))[:3]
        return WindowFactGraph(len(w), _finite(duration * 1000), _finite(len(w) / duration) if duration else None,
            _finite(bits / (500000 * duration) * 100) if duration else None, list(id_stats), dominant,
            id_stats, frames, self._uds(w), self._dbc(w), abnormal, targets, kind, severity, clusters, cal.mode)

    __call__ = explain

    @staticmethod
    def _roles(w, indices, stats):
        roles, used = [], set()
        data_indices = [i for i in indices if not w.is_remote_frame[i]]
        # Detect checksums before counters: XOR can accidentally increment.
        full = [i for i in data_indices if w.dlc[i] == 8]
        if len(full) >= 4:
            for kind in ("xor", "crc8"):
                hits = sum(payload_checksum(w.payload[i, :7].tobytes(), kind) == int(w.payload[i, 7]) for i in full)
                if hits / len(full) >= .75 and len(set(map(int, w.payload[full, 7]))) >= 3:
                    roles.append(dict(role="checksum_like", byte_start=7, byte_end=7, checksum_kind=kind,
                                      support=hits, observations=len(full), confidence="inferred"))
                    used.add(7)
                    break
        for byte in range(8):
            valid = [i for i in data_indices if w.dlc[i] > byte]
            if byte in used or not valid:
                continue
            values = w.payload[valid, byte].astype(int)
            candidates = []
            if len(values) >= 5 and (stats.counter_byte is None or stats.counter_byte == byte):
                for shift, modulus in ((0, 256), (0, 16), (4, 16)):
                    seq = (values >> shift) % modulus
                    hits = np.mean(np.diff(seq) % modulus == 1)
                    if hits >= .9:
                        candidates.append((float(hits), shift, modulus))
            candidates.sort(key=lambda x: -x[0])
            if stats.counter_byte == byte:
                # Calibration identifies a nibble. Only promote to a whole byte
                # when observed carry across nibble rollover supports it.
                full = next((c for c in candidates if c[2] == 256 and np.any((values[:-1] & 15) == 15) and c[0] == 1.), None)
                candidates = [full] if full else [(1., stats.counter_shift, 16)]
            if candidates:
                _, shift, modulus = candidates[0]
                roles.append(dict(role="rolling_counter", byte_start=byte, byte_end=byte, shift=shift, modulus=modulus, confidence="inferred"))
                used.add(byte)
        # Preserve calibrated reserved-byte roles even when the window flips
        # those bytes; anomaly labels are not needed to identify the violation.
        for byte in range(8):
            mask = ((stats.constant_zero_mask | stats.constant_one_mask) >> (8 * byte)) & 255
            if byte not in used and mask == 255 and stats.count >= 2 and any(w.dlc[i] > byte for i in data_indices):
                roles.append(dict(role="constant_padding", byte_start=byte, byte_end=byte,
                                  confidence="calibrated_constant", constant_mask=mask))
                used.add(byte)
        for byte in range(8):
            valid = [i for i in data_indices if w.dlc[i] > byte]
            if byte in used or not valid:
                continue
            values = w.payload[valid, byte].astype(int)
            # Adjacent little/big endian curves: prefer the smoother normalized
            # trajectory, retain explicit inference rather than physical names.
            pair = None
            if byte < 7 and byte + 1 not in used and len(valid) >= 4 and all(w.dlc[i] > byte + 1 for i in valid):
                raw = w.payload[valid, byte:byte + 2].astype(int)
                options = [(raw[:, 0] + raw[:, 1] * 256, "little"), (raw[:, 0] * 256 + raw[:, 1], "big")]
                seq, order = min(options, key=lambda x: float(np.median(np.abs(np.diff(x[0])))))
                if len(np.unique(seq)) > 3 and np.median(np.abs(np.diff(seq))) < 2048:
                    pair = seq, order
            if pair is not None:
                seq, order = pair
                roles.append(dict(role="continuous_sensor", byte_start=byte, byte_end=byte + 1,
                    byte_order=order, trend=_trend(seq), start=float(seq[0]), end=float(seq[-1]),
                    median_abs_delta=float(np.median(np.abs(np.diff(seq)))), confidence="inferred"))
                used.update((byte, byte + 1))
                continue
            unique = len(np.unique(values))
            role = "constant_padding" if unique == 1 else "discrete_flag" if unique <= 3 else "continuous_sensor"
            item = dict(role=role, byte_start=byte, byte_end=byte, entropy_bits=_entropy(values), confidence="inferred")
            if role == "continuous_sensor":
                item.update(trend=_trend(values), start=float(values[0]), end=float(values[-1]),
                            median_abs_delta=float(np.median(np.abs(np.diff(values)))))
            roles.append(item)
            used.add(byte)
        return sorted(roles, key=lambda x: x["byte_start"])

    @staticmethod
    def _uds(w):
        requests, sessions = [], []
        for i, f in enumerate(w):
            p, key = f.data, f.arbitration_id
            if f.is_extended_id or len(p) < 2 or not 1 <= p[0] <= min(7, len(p) - 1):
                continue
            body = p[1:1 + p[0]]
            if (key == 0x7DF or 0x7E0 <= key <= 0x7E7) and body[0] in (1, 0x10, 0x22):
                requests.append((i, key, body))
            elif 0x7E8 <= key <= 0x7EF:
                for a, request_id, req in reversed(requests):
                    selector_len = 2 if req[0] == 0x22 else 1
                    if (request_id == 0x7DF or key == request_id + 8) and body[0] == req[0] + 0x40 and len(req) > selector_len and body[1:1 + selector_len] == req[1:1 + selector_len]:
                        sessions.append(dict(request_index=a, response_index=i, request_id=hex_id(request_id),
                            response_id=hex_id(key), sid=int(req[0]), positive_sid=int(body[0])))
                        break
        return sessions

    @staticmethod
    def _dbc(w):
        result = []
        for key, message in sorted(w.dbc_messages.items()):
            for signal in message.signals:
                samples = []
                for i in np.flatnonzero((w.arbitration_ids == key) & ~w.is_remote_frame):
                    data = w.payload[i, :w.dlc[i]].tobytes()
                    if max(signal.bit_positions()) >= len(data) * 8:
                        continue
                    value = signal.decode(data)
                    if not math.isfinite(value):
                        raise ValueError("non-finite DBC physical conversion")
                    samples.append((int(i), value))
                if not samples:
                    continue
                values = [v for _, v in samples]
                rates = [_finite((v2 - v1) / float(w.timestamps[b] - w.timestamps[a])) for (a, v1), (b, v2) in zip(samples, samples[1:]) if w.timestamps[b] > w.timestamps[a]]
                result.append(dict(can_id=hex_id(key), name=signal.name, unit=signal.unit,
                    start=values[0], end=values[-1], minimum=min(values), maximum=max(values),
                    max_abs_rate=max(map(abs, rates)) if rates else None, trend=_trend(values),
                    out_of_range_indices=[i for i, v in samples if (signal.minimum is not None and v < signal.minimum) or (signal.maximum is not None and v > signal.maximum)],
                    sample_indices=[i for i, _ in samples]))
        return result
