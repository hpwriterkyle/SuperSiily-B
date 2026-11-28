"""WP1 acceptance: real parsers, numeric invariants, causal history and environment.

CUDA/Qwen checks are mandatory, never skipped. Run from the configured .venv.
"""
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from can_llm_ids import AttackType, CANFrame, CANWindow, AlertOutput, bitsandbytes_available
from can_llm_ids.schema import SignalSpec, DBCMessageSpec
from can_llm_ids.data.parsers import (
    parse_hcrl_csv, parse_hcrl_car_hacking, parse_hcrl_survival, parse_generic_csv,
    parse_socketcan, parse_asc, parse_dbc, decode_dbc_payload,
    generate_realistic_vehicle_session, payload_checksum,
)
from can_llm_ids.data.splitter import split_session_chronologically, build_lovo_splits, extract_sliding_windows
from can_llm_ids.data.augmentations import (
    SyncedIDPermutation, ClockRateScaling, CounterfactualTwinEngine, HardBenignTransientTwin, PayloadLayout,
)
from can_llm_ids.features.calibrator import OnlineVehicleCalibrator, IDStatistics
from can_llm_ids.features.tokenizer import CANFrameTokenizer, FEATURE_INDEX as F


@pytest.fixture(scope="module")
def session():
    return generate_realistic_vehicle_session("Sonata", duration_sec=9, seed=42)


@pytest.fixture(scope="module")
def calibrated(session):
    return OnlineVehicleCalibrator().fit(session)


@pytest.fixture
def window(session):
    return next(extract_sliding_windows(session[1500:], source_offset=1500))


@pytest.mark.parametrize("dlc", [2, 5, 8])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("flag", ["R", "T"])
@pytest.mark.parametrize("parser", [parse_hcrl_car_hacking, parse_hcrl_survival])
def test_hcrl_variable_width(dlc, padded, flag, parser):
    row = ["1478198376.000001", "0316", str(dlc)] + [f"{k:02x}" for k in range(dlc)]
    if padded:
        row += [""] * (8 - dlc)
    row += [flag]
    frame, = parser(io.StringIO(",".join(row)), attack_type=AttackType.FUZZY)
    assert frame.arbitration_id == 0x316 and frame.dlc == dlc
    assert frame.data == bytes(range(dlc))
    assert frame.is_attack == (flag == "T")
    assert frame.attack_type == (AttackType.FUZZY if flag == "T" else AttackType.NORMAL)


@pytest.mark.parametrize("text", ["0,123,9,00,R", "0,123,2,00,R", "0,123,2,00,01,X", "0,123,2,GG,01,T"])
def test_hcrl_rejects_malformed(text):
    with pytest.raises(ValueError, match="HCRL line"):
        list(parse_hcrl_csv(io.StringIO(text)))


def test_dbc_endianness_and_signed_values():
    dbc = '''BO_ 291 ECU: 8 ECU
 SG_ intel : 0|16@1+ (0.5,-10) [0|10000] "rpm" X
 SG_ motorola : 23|16@0+ (0.25,2) [0|10000] "km/h" X
 SG_ signed_le : 32|12@1- (2,-1) [-4096|4095] "deg" X
 SG_ signed_be : 55|12@0- (1,0) [-2048|2047] "A" X
'''
    messages = parse_dbc(io.StringIO(dbc))
    data = bytes.fromhex("34 12 12 34 FE 0F FF E0")
    values = decode_dbc_payload(messages[0x123], data)
    assert values == {"intel": 0x1234 * .5 - 10, "motorola": 0x1234 * .25 + 2,
                      "signed_le": -5., "signed_be": -2.}
    assert messages[0x123].signals[0].unit == "rpm"
    # Motorola sawtooth starting inside a byte: 3..0,15..8.
    assert SignalSpec("cross", 3, 12, "big_endian").decode(bytes.fromhex("0A BC")) == 0xABC
    with pytest.raises(ValueError, match="short payload"):
        messages[0x123].decode(bytes(2))
    extended = parse_dbc(io.StringIO('BO_ 2147483939 E: 8 ECU\n'))
    assert extended[0x123].is_extended_id
    with pytest.raises(ValueError, match="multiplexed"):
        parse_dbc(io.StringIO('BO_ 291 E: 8 ECU\n SG_ mode M : 0|8@1+ (1,0) [0|255] "" X\n'))


def test_generic_socketcan_and_vector_asc(tmp_path):
    csv_path = tmp_path / "generic.csv"
    csv_path.write_text("timestamp,can_id,dlc,data,flag,attack_type\n0.1,18FF1234,2,AA BB,T,Replay\n", encoding="utf-8")
    frame, = parse_generic_csv(csv_path)
    assert frame.is_extended_id and frame.attack_type == AttackType.REPLAY
    compact = list(parse_socketcan(io.StringIO("(1.0) can0 123#AABB\n(1.1) can0 00000123#R3\n(1.2) can0 456 [2] 01 02\n")))
    assert compact[0].data == bytes.fromhex("AA BB")
    assert compact[1].is_extended_id and compact[1].is_remote_frame and compact[1].dlc == 3
    assert compact[2].data == b"\x01\x02"
    asc = list(parse_asc(io.StringIO("date today\nbase hex timestamps absolute\n0.100 1 123 Rx d 2 AA BB\n0.200 1 18FF1234x Tx r 3\n")))
    assert asc[0].data == compact[0].data and asc[1].is_remote_frame
    dec = list(parse_asc(io.StringIO("base dec timestamps relative\n0.1 1 291 Rx d 2 170 187\n0.2 1 291 Rx d 1 255\n")))
    assert dec[1].timestamp == pytest.approx(.3) and dec[0].arbitration_id == 291
    with pytest.raises(ValueError):
        list(parse_socketcan(io.StringIO("(0.1) can0 123##100")))


def test_schema_arrays_and_validation(window):
    assert window.payload.dtype == np.uint8 and window.timestamps.dtype == np.float64
    assert np.shares_memory(window[:10].payload, window.payload)
    assert CANWindow.from_frames(window)[0] == window[0]
    with pytest.raises(ValueError):
        CANFrame(0, 0x800, 0, b"")
    with pytest.raises(ValueError):
        CANFrame(float("nan"), 0, 0, b"")
    with pytest.raises(ValueError):
        CANFrame(0, 0, 2, b"\x00")
    with pytest.raises(ValueError):
        CANFrame(0, 0, 0, b"", is_attack=True)


def test_alert_json_extract_and_validation():
    obj = dict(alert=True, severity="high", attack_type="Masquerade", confidence=.9,
               anomalous_frame_indices=[1, 63], target_can_ids=["0x18e"], forensic_summary='Brace } and "quote".')
    alert = AlertOutput.from_llm_output("before {bad}\n```json\n" + json.dumps(obj) + "\n``` after")
    assert alert.target_can_ids == ["0x18E"] and alert.attack_type == AttackType.MASQUERADE
    for changes in ({"alert": "false"}, {"confidence": float("nan")}, {"confidence": ".9"}, {"anomalous_frame_indices": [64]},
                    {"anomalous_frame_indices": [True]}, {"target_can_ids": ["0xFFFFFFFF"]},
                    {"alert": False}, {"target_can_ids": ["0x01", "0x1"]}):
        with pytest.raises(ValueError):
            AlertOutput.from_llm_output(json.dumps(obj | changes))
    with pytest.raises(ValueError):
        AlertOutput.from_llm_output(json.dumps(obj).replace('"alert": true', '"alert": false, "alert": true'))


def test_cuda_runtime_and_qwen35_import():
    import torch
    import transformers
    from transformers import Qwen3_5ForConditionalGeneration
    import peft
    import accelerate
    import safetensors
    assert torch.cuda.is_available(), "WP1 acceptance requires a working CUDA GPU"
    assert torch.version.cuda.startswith("12.")
    x = torch.arange(16, device="cuda", dtype=torch.float32).reshape(4, 4)
    assert torch.isfinite(x @ x.T).all().item()
    assert (x @ x.T)[0, 0].item() == 14
    assert Qwen3_5ForConditionalGeneration.__name__ == "Qwen3_5ForConditionalGeneration"
    print(f"torch={torch.__version__}, CUDA={torch.version.cuda}, GPU={torch.cuda.get_device_name(0)}, transformers={transformers.__version__}")
    assert isinstance(bitsandbytes_available(), bool)


def test_environment_disk_locations():
    root = Path(__file__).resolve().parents[1]
    assert Path(sys.prefix).resolve() == root / ".venv"
    for name in ("PIP_CACHE_DIR", "TMP", "TEMP"):
        assert Path(os.environ[name]).resolve().is_relative_to(root / ".cache")


def test_extreme_features_and_contract():
    frames = [CANFrame(1, 0x123, 0, b""), CANFrame(1, 0x123, 3, b"\x00\x00\x00"),
              CANFrame(.998, 0x123, 3, b"\xff\x00\x0f"), CANFrame(1.1, 0x456, 8, bytes(8)),
              CANFrame(100, 0x123, 0, b""), CANFrame(100, 0x7DF, 8, bytes(8)),
              CANFrame(100, 0x1FFFFFFF, 3, b"\x01\x02\x03", True),
              CANFrame(100.1, 0x123, 3, b"", is_remote_frame=True)]
    calibration = OnlineVehicleCalibrator()
    calibration.stats[0x123] = IDStatistics(mean_dt=0, std_dt=0, count=10)
    out = CANFrameTokenizer(calibration)(frames)
    cont = out["cont_feats"]
    assert np.isfinite(cont).all() and cont.dtype == np.float32
    assert out["frame_mask"].dtype == bool and out["frame_mask"].sum() == len(frames)
    for name in ("id_nibbles", "local_slot_id", "dlc", "payload_bytes", "raw_can_ids"):
        assert out[name].dtype == np.int64
    assert out["id_nibbles"].shape == (64, 8) and out["payload_bits"].shape == (64, 64)
    assert out["timestamps"].dtype == np.float32 and np.all(np.diff(out["timestamps"][:len(frames)]) >= 0)
    assert np.all(out["payload_bytes"][1, 3:] == 256) and np.all(out["payload_bits"][1, 24:] == 0)
    assert np.all(out["payload_bytes"][[0, 7]] == 256)
    assert np.all(cont[[0, 3, 5, 6], F["has_prev_same_id"]] == 0)
    assert np.all(cont[[0, 3, 5, 6], F["r_id"]:F["z_id"] + 1] == 0)
    assert cont[2, F["hamming_distance"]] == pytest.approx(12 / 24)
    assert cont[4, F["hamming_distance"]] == 0
    assert np.max(np.abs(cont[:, F["r_id"]])) <= 6 and np.max(np.abs(cont[:, F["z_id"]])) <= 15
    assert out["local_slot_id"][:7].tolist() == [0, 0, 0, 1, 0, 2, 3]
    restored = (out["id_nibbles"][:len(frames)] << np.arange(28, -1, -4)).sum(axis=1)
    np.testing.assert_array_equal(restored, [f.arbitration_id for f in frames])
    assert np.all(cont[len(frames):] == 0)
    assert np.isfinite(CANFrameTokenizer()([])["cont_feats"]).all()


def test_feature_formulas_and_effective_bytes():
    calibration = OnlineVehicleCalibrator()
    calibration.stats[0x100] = IDStatistics(.1, 0, 0xFF00, 0, 10., 10, 0, 0)
    frames = [CANFrame(0, 0x100, 2, b"\x01\x00"), CANFrame(.11, 0x100, 3, b"\x02\xff\xff")]
    row = CANFrameTokenizer(calibration)(frames)["cont_feats"][1]
    assert row[F["r_id"]] == pytest.approx(np.log10((.11 + 1e-5) / (.1 + 1e-5)))
    assert row[F["z_id"]] == pytest.approx(2.)
    assert row[F["counter_violation"]] == 0 and row[F["constant_bit_violation"]] == 1
    assert row[F["byte_diff_0"]] == pytest.approx(1 / 255)
    assert row[F["byte_diff_1"]] == 1 and row[F["byte_diff_2"]] == 0
    assert row[F["hamming_distance"]] == pytest.approx(10 / 16)


def test_calibrator_prefix_invariance_label_independence_and_json(session, calibrated, tmp_path):
    modified = [replace(f, data=b"\xff" * 8, is_attack=True, attack_type=AttackType.FUZZY)
                if f.timestamp >= session[0].timestamp + 5 else f for f in session]
    assert OnlineVehicleCalibrator().fit(modified).to_json() == calibrated.to_json()
    # Labels are never used to select or filter calibration samples.
    relabeled = [replace(f, is_attack=True, attack_type=AttackType.DOS) for f in session]
    assert OnlineVehicleCalibrator().fit(relabeled).to_json() == calibrated.to_json()
    for stats in calibrated.stats.values():
        assert stats.mean_dt > 0 and stats.freq_hz == pytest.approx(1 / stats.mean_dt)
        assert stats.counter_byte == 6 and stats.counter_shift == 0
        assert stats.constant_zero_mask & stats.constant_one_mask == 0
    path = tmp_path / "calibration.json"
    calibrated.to_json(path)
    assert OnlineVehicleCalibrator.from_json(path).to_json() == calibrated.to_json()
    with pytest.raises(RuntimeError):
        calibrated.fit(session)
    cold = OnlineVehicleCalibrator.uncalibrated()
    assert not cold.stats and cold.mode == "uncalibrated_cold_start"
    with pytest.raises(RuntimeError):
        cold.fit(session)


def test_calibrator_stops_at_boundary_without_future_payload():
    class Boundary:
        timestamp = 5.
        @property
        def arbitration_id(self):
            raise AssertionError("future frame accessed")
    def preamble():
        yield CANFrame(0., 1, 1, b"\xA0")
        yield CANFrame(.1, 1, 1, b"\xA1")
        yield Boundary()
        raise AssertionError("iterator read past boundary")
    stats = OnlineVehicleCalibrator().fit(preamble()).get(1)
    assert stats.count == 2 and stats.mean_dt == .1
    assert stats.constant_one_mask == 0xA0 and stats.constant_zero_mask == 0x5E


def test_splits_no_overlap_or_window_leakage(session):
    arrays = CANWindow.from_frames(session)
    splits = split_session_chronologically(arrays)
    windows = {k: list(extract_sliding_windows(v, stride=16)) for k, v in splits.items()}
    indices = {k: set(np.concatenate([w.source_indices for w in value])) for k, value in windows.items()}
    for a, b in (("train", "val"), ("val", "test"), ("train", "test")):
        assert indices[a].isdisjoint(indices[b])
        assert min(indices[b]) - max(indices[a]) > 64
    assert all(not value[0].prev_ts_by_id for value in windows.values())
    with pytest.raises(ValueError):
        split_session_chronologically(session, guard_gap_frames=63)


def test_lovo_sessions_remain_separate(session):
    sessions = {"a": session, "b": session[:1000], "c": session[:1200]}
    result = build_lovo_splits(sessions, "c")
    assert set(result["train"]) == set(result["val"]) == {"a", "b"}
    assert set(result["test"]) == {"c"} and result["test"]["c"] is sessions["c"]
    for key in ("a", "b"):
        assert not set(map(id, result["train"][key])) & set(map(id, result["val"][key]))


def test_overlapping_window_predecessors_and_cold_start():
    frames = [CANFrame(i * .01, i % 3, 1, bytes([i])) for i in range(100)]
    ts, payload = {}, {}
    windows = list(extract_sliding_windows(frames, window_size=16, stride=4, prev_ts_by_id=ts, prev_payload_by_id=payload))
    for index, window in enumerate(windows):
        start = index * 4
        expected_ts, expected_data = {}, {}
        for f in frames[:start]:
            expected_ts[f.arbitration_id], expected_data[f.arbitration_id] = f.timestamp, f.data
        assert window.prev_ts_by_id == expected_ts and window.prev_payload_by_id == expected_data
        before = window.prev_ts_by_id.copy()
        CANFrameTokenizer()(window)
        assert before == window.prev_ts_by_id
    assert ts == {f.arbitration_id: f.timestamp for f in frames}
    assert payload == {f.arbitration_id: f.data for f in frames}
    dropped = list(extract_sliding_windows(frames, window_size=16, stride=4, training=True, cold_start_prob=1, seed=0))
    assert all(not w.prev_ts_by_id and not w.prev_payload_by_id for w in dropped)
    resumed = list(extract_sliding_windows(frames[:4], window_size=4, prev_ts_by_id={100: -1.}, prev_payload_by_id={100: b"a"}))
    assert resumed[0].prev_ts_by_id[100] == -1


@pytest.mark.parametrize("seed", range(10))
def test_synced_id_permutation_exact_invariants(window, calibrated, seed):
    twin = CounterfactualTwinEngine(seed=3).generate(window, "A5", calibrator=calibrated)
    twin.prev_ts_by_id = {int(window.arbitration_ids[0]): window.timestamps[0] - .02}
    twin.prev_payload_by_id = {int(window.arbitration_ids[0]): window[0].data}
    key = int(window.arbitration_ids[0])
    twin.dbc_messages[key] = DBCMessageSpec(key, "ECU", 8)
    old_stats = calibrated.to_json()
    out, cal, mapping = SyncedIDPermutation(seed=seed)(twin, calibrated, force=True)
    before, after = CANFrameTokenizer(calibrated)(twin), CANFrameTokenizer(cal)(out)
    for name in ("r_id", "z_id", "has_prev_same_id", "hamming_distance", "counter_violation", "constant_bit_violation"):
        np.testing.assert_array_equal(before["cont_feats"][:, F[name]], after["cont_feats"][:, F[name]])
    a, b = before["raw_can_ids"], after["raw_can_ids"]
    np.testing.assert_array_equal(a[:, None] == a[None, :], b[:, None] == b[None, :])
    assert len(set(mapping.values())) == len(mapping)
    assert all(0x10 <= new <= 0x7CF for old, new in mapping.items() if old != 0)
    assert out.dbc_messages[mapping[key]].arbitration_id == mapping[key]
    assert out.annotation.target_can_ids == [f"0x{mapping[int(x, 16)]:03X}" for x in twin.annotation.target_can_ids]
    assert calibrated.to_json() == old_stats


def test_permutation_anchors_padding_and_extended_ids():
    ids = [0, 0x7DF, 0x7E0, 0x7E8, 0x7EF, 0x123, 0x1FFFFFFF]
    window = CANWindow.from_frames([CANFrame(i, key, 0, b"", key > 0x7FF) for i, key in enumerate(ids)])
    cold = OnlineVehicleCalibrator.uncalibrated()
    values = set()
    for seed in range(40):
        out, cal, mapping = SyncedIDPermutation(seed=seed)(window, cold, force=True)
        assert 0 <= mapping[0] <= 15
        values.add(mapping[0])
        assert all(mapping[k] == k for k in ids[1:5])
        assert mapping[ids[-1]] > 0x7FF
        a, b = CANFrameTokenizer(cold)(window)["raw_can_ids"], CANFrameTokenizer(cal)(out)["raw_can_ids"]
        np.testing.assert_array_equal(a[:, None] == a[None, :], b[:, None] == b[None, :])
    assert 0 in values and len(values) > 1


def test_clock_rate_scaling_sync(window, calibrated):
    key = int(window.arbitration_ids[0])
    window.prev_ts_by_id[key] = .5
    out, cal, factor = ClockRateScaling()(window, calibrated, factor=1.25)
    np.testing.assert_array_equal(out.timestamps, window.timestamps * 1.25)
    assert out.prev_ts_by_id[key] == .625
    for key, stats in calibrated.stats.items():
        assert cal.get(key).mean_dt == stats.mean_dt * factor
        assert cal.get(key).std_dt == stats.std_dt * factor
        assert cal.get(key).freq_hz == stats.freq_hz / factor
        assert cal.get(key).constant_one_mask == stats.constant_one_mask
    with pytest.raises(ValueError):
        ClockRateScaling()(window, calibrated, factor=0)


def test_annotation_text_and_clock_description_sync(window, calibrated):
    twin = CounterfactualTwinEngine(seed=0)(window, "A5")
    key = int(twin.annotation.target_can_ids[0], 16)
    twin.annotation.forensic_summary = f"0x{key:03X}: period 20ms, residual 4毫秒."
    out, cal, mapping = SyncedIDPermutation(seed=0)(twin, calibrated, force=True)
    assert out.annotation.forensic_summary == f"0x{mapping[key]:03X}: period 20ms, residual 4毫秒."
    scaled, _, _ = ClockRateScaling()(out, cal, factor=1.25)
    assert scaled.annotation.forensic_summary == f"0x{mapping[key]:03X}: period 25ms, residual 5毫秒."
    assert twin.annotation.forensic_summary == f"0x{key:03X}: period 20ms, residual 4毫秒."


@pytest.mark.parametrize("attack", ["A1", "A2", "A3", "A4", "A5"])
@pytest.mark.parametrize("n_edits", [1, 3, 6])
def test_malicious_twins_labels_and_minimal_edits(window, calibrated, attack, n_edits):
    original = list(window)
    out = CounterfactualTwinEngine(seed=7)(window, attack, calibrator=calibrated, n_edits=n_edits)
    assert len(out) == 64 and 1 <= int(out.is_attack.sum()) <= 6
    assert out.annotation.anomalous_frame_indices == np.flatnonzero(out.is_attack).tolist()
    assert out.annotation.attack_type == CounterfactualTwinEngine.attack_types[attack]
    assert out.annotation.target_can_ids == [f"0x{k:03X}" for k in sorted(set(out.arbitration_ids[out.is_attack]))]
    changed = 0
    lookup = dict(zip(window.source_indices, original))
    for f, index in zip(out, out.source_indices):
        if index == -1 or f != lookup[index]:
            changed += 1
        assert f.attack_type == (CounterfactualTwinEngine.attack_types[attack] if f.is_attack else AttackType.NORMAL)
    assert changed <= 6
    assert list(window) == original
    assert np.isfinite(CANFrameTokenizer(calibrated)(out)["cont_feats"]).all()
    if attack == "A5":
        np.testing.assert_array_equal(out.timestamps, window.timestamps)
        np.testing.assert_array_equal(out.arbitration_ids, window.arbitration_ids)
        for index in np.flatnonzero(out.is_attack):
            assert out[index].data[:2] != window[index].data[:2]
            assert out[index].data[6] == window[index].data[6]
            assert payload_checksum(out[index].data[:7]) == out[index].data[7]
            previous = next(out[j] for j in range(index - 1, -1, -1) if out[j].arbitration_id == out[index].arbitration_id)
            jump = abs(int.from_bytes(out[index].data[:2], "little") - int.from_bytes(previous.data[:2], "little"))
            assert jump > 8000 * (out[index].timestamp - previous.timestamp)
    if attack == "A1":
        for index in np.flatnonzero(out.is_attack):
            f = out[index]
            previous = [g for g in original if g.arbitration_id == f.arbitration_id and g.timestamp < f.timestamp][-1]
            following = [g for g in original if g.arbitration_id == f.arbitration_id and g.timestamp > f.timestamp][0]
            phase = (f.timestamp - previous.timestamp) / (following.timestamp - previous.timestamp)
            assert .05 <= phase <= .45
            assert previous in list(out) and following in list(out)
    if attack == "A2":
        assert np.all(out.arbitration_ids[out.is_attack] == 0)
        burst_dt = np.diff(out.timestamps[out.is_attack])
        assert np.all((burst_dt >= .0001 - 1e-12) & (burst_dt <= .0005 + 1e-12))
        assert any(not f.is_attack and f.timestamp > lookup[index].timestamp for f, index in zip(out, out.source_indices) if index != -1)
    if attack == "A3":
        features = CANFrameTokenizer(calibrated)(out)["cont_feats"]
        assert np.all(features[out.is_attack, F["constant_bit_violation"]] > 0)
    if attack == "A4":
        features = CANFrameTokenizer(calibrated)(out)["cont_feats"]
        assert np.all(features[out.is_attack, F["counter_violation"]] == 1)


@pytest.mark.parametrize("checksum", ["xor", "crc8"])
@pytest.mark.parametrize("acceleration", [True, False])
def test_hard_benign_dynamics_counter_checksum_uds(checksum, acceleration):
    session = generate_realistic_vehicle_session("Soul", 8, checksum=checksum)
    cal = OnlineVehicleCalibrator().fit(session)
    window = next(extract_sliding_windows(session[1000:], source_offset=1000))
    out = HardBenignTransientTwin(seed=42)(window, calibrator=cal, acceleration=acceleration)
    assert not out.is_attack.any() and not out.annotation.alert and np.all(out.attack_types == 0)
    assert {0x7DF, 0x7E8}.issubset(set(out.arbitration_ids))
    request = next(f for f in out if f.arbitration_id == 0x7DF)
    response = next(f for f in out if f.arbitration_id == 0x7E8)
    assert request.timestamp < response.timestamp and request.data[1] == 0x22 and response.data[1] == 0x62
    assert request.data[2:4] == response.data[2:4] == bytes.fromhex("F1 86")
    assert response.data[0] == 4 and response.data[4] == 1
    lookup = dict(zip(window.source_indices, window))
    changes = 0
    for f, index in zip(out, out.source_indices):
        if index != -1:
            original = lookup[index]
            assert f.timestamp == original.timestamp and f.data[4:7] == original.data[4:7]
            assert f.data[7] == payload_checksum(f.data[:7], checksum)
            changes += f.data != original.data
            stats = cal.get(f.arbitration_id)
            value = int.from_bytes(f.data, "little")
            assert value & stats.constant_zero_mask == 0 and ~value & stats.constant_one_mask == 0
    assert changes > 0
    for key in set(out.arbitration_ids) - {0x7DF, 0x7E8}:
        frames = [f for f in out if f.arbitration_id == key]
        for a, b in zip(frames, frames[1:]):
            assert (b.data[6] - a.data[6]) % 16 == 1
            assert abs(int.from_bytes(b.data[:2], "little") - int.from_bytes(a.data[:2], "little")) <= 8000 * (b.timestamp - a.timestamp) + 1


def test_generator_reproducibility_vehicle_variation(session):
    assert session == generate_realistic_vehicle_session("Sonata", 9, seed=42)
    other = generate_realistic_vehicle_session("Spark", 9, seed=42)
    assert set(f.arbitration_id for f in session) != set(f.arbitration_id for f in other)
    assert len(set(f.arbitration_id for f in session)) == 6
    assert all(not f.is_attack and payload_checksum(f.data[:7]) == f.data[7] for f in session)
    assert all(a.timestamp <= b.timestamp for a, b in zip(session, session[1:]))


def test_long_normal_session_has_no_physical_wraparound():
    session = generate_realistic_vehicle_session("long-drive", 650, jitter_std=0)
    previous = {}
    for f in session:
        value = int.from_bytes(f.data[:2], "little")
        if f.arbitration_id in previous:
            t, old = previous[f.arbitration_id]
            assert abs(value - old) <= 1700 * (f.timestamp - t) + 1
        previous[f.arbitration_id] = f.timestamp, value


def test_invalid_augmentation_inputs():
    short = CANWindow.from_frames([CANFrame(0, 1, 0, b""), CANFrame(.1, 2, 0, b"")])
    for attack in ("A1", "A3", "A4", "A5"):
        with pytest.raises(ValueError):
            CounterfactualTwinEngine()(short, attack)
    with pytest.raises(ValueError):
        HardBenignTransientTwin()(short)
    with pytest.raises(ValueError):
        PayloadLayout(counter_byte=0)


def test_randomized_short_frame_numeric_stress():
    rng = np.random.default_rng(2026)
    for _ in range(30):
        frames = []
        for i in range(64):
            dlc = int(rng.integers(0, 9))
            frames.append(CANFrame(float(rng.choice([0., -0.002, 1e-12, 1e6])),
                                   int(rng.integers(0, 2048)), dlc,
                                   rng.integers(0, 256, dlc, dtype=np.uint8).tobytes()))
        encoded = CANFrameTokenizer()(frames)
        assert np.isfinite(encoded["cont_feats"]).all()
        valid = np.arange(8) < np.array([f.dlc for f in frames])[:, None]
        assert np.all(encoded["payload_bytes"][~valid] == 256)
        assert np.all(encoded["payload_bits"].reshape(64, 8, 8)[~valid] == 0)
