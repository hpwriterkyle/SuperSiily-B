"""Streaming classical-CAN readers. Malformed records raise with line numbers.

CSV IDs/payloads are hexadecimal; timestamps are seconds. DBC BO_ IDs are
decimal, including Vector's bit-31 extended-ID marker. CAN FD and multiplexed
DBC signals are explicitly unsupported rather than silently misdecoded.
"""
from __future__ import annotations

from contextlib import contextmanager
import csv
import hashlib
import io
from pathlib import Path
import re

import numpy as np

from ..schema import AttackType, CANFrame, DBCMessageSpec, SignalSpec


@contextmanager
def _reader(source):
    if hasattr(source, "read"):
        yield source
    elif isinstance(source, str) and ("\n" in source or "\r" in source):
        yield io.StringIO(source)
    else:
        with Path(source).open(encoding="utf-8-sig", newline="") as stream:
            yield stream


def _frame(ts, can_id, dlc, data, attack=False, attack_type=AttackType.SPOOFING, extended=None, remote=False):
    can_id = int(str(can_id).rstrip("xX"), 16) if isinstance(can_id, str) else int(can_id)
    return CANFrame(float(ts), can_id, int(dlc), bytes(data),
                    can_id > 0x7FF if extended is None else extended, remote,
                    attack, AttackType(attack_type) if attack else AttackType.NORMAL)


def parse_hcrl_csv(source, attack_type=AttackType.SPOOFING):
    """Car-Hacking/Survival: timestamp,ID,DLC,0..8 bytes,R/T.

    Accept both compact DLC-dependent flag placement and 12-column padding.
    For attack recordings pass the recording's attack type explicitly.
    """
    with _reader(source) as stream:
        for line, row in enumerate(csv.reader(stream), 1):
            row = [s.strip() for s in row]
            if not row or not any(row) or row[0].startswith("#"):
                continue
            if row[0].lower() in ("timestamp", "time"):
                continue
            try:
                dlc = int(row[2])
                if not 0 <= dlc <= 8:
                    raise ValueError("unsupported DLC")
                payload = bytes(int(s, 16) for s in row[3:3 + dlc])
                flags = [s.upper() for s in row[3 + dlc:] if s.upper() in ("R", "T")]
                if len(flags) != 1:
                    raise ValueError("expected exactly one R/T flag after valid payload")
                yield _frame(row[0], row[1], dlc, payload, flags[0] == "T", attack_type)
            except (ValueError, IndexError) as exc:
                raise ValueError(f"HCRL line {line}: {exc}") from exc


parse_hcrl_car_hacking = parse_hcrl_csv
parse_hcrl_survival = parse_hcrl_csv


def _bool(value):
    value = str(value).strip().lower()
    if value in ("1", "true", "t", "attack"):
        return True
    if value in ("0", "false", "r", "normal", ""):
        return False
    raise ValueError(f"invalid boolean {value!r}")


def parse_generic_csv(source, attack_type=AttackType.SPOOFING):
    """Header-based CSV (also ROAD exports); data is a packed/spaced hex string."""
    with _reader(source) as stream:
        for line, raw in enumerate(csv.DictReader(stream), 2):
            row = {k.strip().lower(): v.strip() for k, v in raw.items() if k is not None and v is not None}
            try:
                ts = row.get("timestamp", row.get("time"))
                can_id = row.get("arbitration_id", row.get("can_id", row.get("id")))
                remote = _bool(row.get("is_remote_frame", "false"))
                payload = bytes.fromhex(row.get("data", row.get("payload", "")).replace("0x", ""))
                dlc = int(row.get("dlc", len(payload)))
                attack = _bool(row.get("is_attack", row.get("flag", row.get("label", "false"))))
                yield _frame(ts, can_id, dlc, payload, attack,
                             row.get("attack_type", attack_type),
                             _bool(row["is_extended_id"]) if "is_extended_id" in row else None, remote)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"CSV line {line}: {exc}") from exc


def parse_socketcan(source):
    """candump compact '(seconds) can0 123#DEAD' and '-L' RTR formats."""
    compact = re.compile(r"^\s*\(([-+\d.eE]+)\)\s+\S+\s+([\dA-Fa-f]{1,8})#(\S*)\s*$")
    expanded = re.compile(r"^\s*\(([-+\d.eE]+)\)\s+\S+\s+([\dA-Fa-f]{1,8})\s+\[(\d)\]\s*(.*?)\s*$")
    with _reader(source) as stream:
        for line, text in enumerate(stream, 1):
            if not text.strip() or text.lstrip().startswith("#"):
                continue
            m = compact.match(text)
            if m:
                ts, can_id, data = m.groups()
                remote = data.upper().startswith("R")
                try:
                    payload = b"" if remote else bytes.fromhex(data)
                    dlc = int(data[1:] or 0) if remote else len(payload)
                    yield _frame(ts, can_id, dlc, payload, extended=len(can_id) > 3, remote=remote)
                except ValueError as exc:
                    raise ValueError(f"SocketCAN line {line}: {exc}") from exc
            else:
                m = expanded.match(text)
                if not m:
                    raise ValueError(f"SocketCAN line {line}: unsupported record")
                ts, can_id, dlc, data = m.groups()
                yield _frame(ts, can_id, dlc, bytes.fromhex(data), extended=len(can_id) > 3)


def parse_asc(source):
    """Vector ASC classic CAN; honors base hex/dec and relative timestamp mode."""
    base, relative, clock = 16, False, 0.0
    with _reader(source) as stream:
        for line, text in enumerate(stream, 1):
            fields = text.split()
            if not fields:
                continue
            if fields[0].lower() == "base":
                base = 10 if fields[1].lower() == "dec" else 16
                relative = "relative" in text.lower()
                continue
            if not re.match(r"^[+-]?\d+(?:\.\d+)?$", fields[0]):
                continue
            # Ignore documented non-frame ASC event records.
            if len(fields) > 1 and fields[1] in ("Start", "End", "ErrorFrame", "Statistic:"):
                continue
            try:
                ts, channel, id_text, direction, kind, dlc_text, *data = fields
                if direction not in ("Rx", "Tx") or kind.lower() not in ("d", "r"):
                    raise ValueError("unsupported CAN/FD event")
                delta = float(ts)
                clock = clock + delta if relative else delta
                extended = id_text.lower().endswith("x")
                can_id, dlc = int(id_text.rstrip("xX"), base), int(dlc_text)
                remote = kind.lower() == "r"
                payload = b"" if remote else bytes(int(x, base) for x in data[:dlc])
                yield _frame(clock, can_id, dlc, payload, extended=extended, remote=remote)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"ASC line {line}: {exc}") from exc


def parse_dbc(source) -> dict[int, DBCMessageSpec]:
    messages, current = {}, None
    bo = re.compile(r"^BO_\s+(\d+)\s+(\w+)\s*:\s*(\d+)\s+\S+")
    sg = re.compile(r'^SG_\s+(\w+)\s*:\s*(\d+)\|(\d+)@([01])([+-])\s*\(([^,]+),([^\)]+)\)\s*\[([^|]+)\|([^\]]+)\]\s*"([^"]*)"')
    with _reader(source) as stream:
        for line, text in enumerate(stream, 1):
            text = text.strip()
            if text.startswith("BO_ "):
                match = bo.match(text)
                if not match:
                    raise ValueError(f"DBC line {line}: malformed BO_")
                raw_id, name, dlc = match.groups()
                raw_id, dlc = int(raw_id), int(dlc)
                can_id = raw_id & 0x1FFFFFFF
                if dlc > 8 or raw_id >= 1 << 32 or raw_id & 0x60000000 or can_id in messages:
                    raise ValueError(f"DBC line {line}: invalid/duplicate classic CAN message")
                current = DBCMessageSpec(can_id, name, dlc, is_extended_id=bool(raw_id & 0x80000000) or can_id > 0x7FF)
                messages[can_id] = current
            elif text.startswith("SG_ "):
                match = sg.match(text)
                if not match or current is None:
                    raise ValueError(f"DBC line {line}: malformed or multiplexed SG_ (unsupported)")
                name, start, length, order, sign, scale, offset, minimum, maximum, unit = match.groups()
                signal = SignalSpec(name, int(start), int(length), "little_endian" if order == "1" else "big_endian",
                                    sign == "-", float(scale), float(offset), unit, float(minimum), float(maximum))
                if max(signal.bit_positions()) >= current.dlc * 8 or any(s.name == name for s in current.signals):
                    raise ValueError(f"DBC line {line}: overlapping name or signal beyond DLC")
                current.signals.append(signal)
    return messages


def decode_dbc_payload(message: DBCMessageSpec, payload: bytes) -> dict[str, float]:
    return message.decode(payload)


def payload_checksum(data: bytes, kind="xor") -> int:
    """XOR or CRC-8/SAE-J1850 (poly 0x1D, init/xorout 0xFF)."""
    if kind == "xor":
        result = 0
        for value in data:
            result ^= value
        return result
    if kind != "crc8":
        raise ValueError("checksum must be xor or crc8")
    crc = 0xFF
    for value in data:
        crc ^= value
        for _ in range(8):
            crc = ((crc << 1) ^ (0x1D if crc & 0x80 else 0)) & 0xFF
    return crc ^ 0xFF


def generate_realistic_vehicle_session(vehicle_id="sedan", duration_sec=10.0, *, seed=0,
                                       start_timestamp=0.0, checksum="xor", jitter_std=0.00001):
    """Deterministic multi-ECU test data, not a validated vehicle physics model.

    Bytes 0:2/2:4 are smooth little-endian 16-bit signals; 4/5 are static
    flags; byte 6 low nibble counts mod 16, high nibble is reserved; 7 is
    checksum. Different vehicle names change IDs, periods, phases and signals.
    """
    if duration_sec <= 0 or jitter_std < 0 or not np.isfinite([duration_sec, start_timestamp, jitter_std]).all():
        raise ValueError("invalid session parameters")
    vehicle_seed = int.from_bytes(hashlib.sha256(str(vehicle_id).encode()).digest()[:4], "little")
    rng = np.random.default_rng(np.random.SeedSequence([seed, vehicle_seed]))
    ids = rng.choice(np.arange(0x20, 0x700), size=6, replace=False)
    periods = np.array([.010, .020, .025, .040, .050, .100]) * rng.uniform(.85, 1.15)
    frames = []
    for ecu, (can_id, period) in enumerate(zip(ids, periods)):
        phase = rng.uniform(0, period)
        last = -np.inf
        for k, nominal in enumerate(np.arange(phase, duration_sec, period)):
            t = max(last + 1e-6, float(nominal + rng.normal(0, jitter_std)), 0.0)
            if t >= duration_sec:
                break
            last = t
            # Saturating ramp stays smooth even in million-frame sessions;
            # integer modulo would create false attack-like wraparound jumps.
            signal = int(18000 + 500 * ecu + 2200 * np.sin(t * .7 + ecu) + 1500 * np.tanh(t / 20))
            second = int(10000 + 1200 * np.sin(t * .3 + ecu / 2))
            payload = bytearray(signal.to_bytes(2, "little") + second.to_bytes(2, "little") + bytes([0xA0 | ecu, 0x55, 0xB0 | (k % 16)]))
            payload.append(payload_checksum(payload, checksum))
            frames.append(CANFrame(start_timestamp + t, int(can_id), 8, bytes(payload)))
    return sorted(frames, key=lambda f: f.timestamp)
