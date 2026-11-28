"""WP4 offline integration tests; real compact Qwen, no downloaded weights."""
import json
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from can_llm_ids.data.dataset import build_offline_tokenizer
from can_llm_ids.data.parsers import generate_realistic_vehicle_session
from can_llm_ids.data.splitter import extract_sliding_windows, split_session_chronologically
from can_llm_ids.features.calibrator import OnlineVehicleCalibrator
from can_llm_ids.models import (CANBridgeConfig, CANQwenModel, LoRASetupConfig, build_compact_qwen35_config,
    load_qwen35_backbone, load_git_portable_checkpoint, RandomBaseline, StatEntropyIDS, ResCNNBiLSTMIDS, PureCANTransformerIDS)
from can_llm_ids.models.baselines import feature_tensors, prepare_supervised_window_dataset
from can_llm_ids.training import (LossWeightsConfig, weighted_causal_lm_loss, masked_frame_focal_loss,
    compute_joint_can_llm_loss, TrainingConfig, StageHyperparameters, ThreeStageTrainer)
from can_llm_ids.evaluation import (compute_window_metrics, compute_frame_localization_metrics,
    ensure_labeled_evaluation_windows, run_single_dataset_benchmark, run_lovo_unseen_vehicle_benchmark)
from can_llm_ids.evaluation.benchmark_runner import split_normal_preamble
from can_llm_ids.evaluation.metrics import select_threshold, evaluate_explanation_consistency
from can_llm_ids.models import DualPathPrediction
from can_llm_ids.schema import AlertOutput
from can_llm_ids.cli.main import main


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(min(old, 4))
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope="module")
def sessions():
    return {name: generate_realistic_vehicle_session(name, 12., seed=7) for name in ("Sonata", "Soul", "Spark")}


@pytest.fixture(scope="module")
def split_data(sessions):
    windows = {k: [] for k in ("train", "val", "test")}
    cals = {k: [] for k in windows}
    for name in ("Sonata", "Soul"):
        cal, traffic = split_normal_preamble(sessions[name])
        for key, frames in split_session_chronologically(traffic).items():
            ws = list(extract_sliding_windows(frames, stride=64))[:5]
            windows[key].extend(ws)
            cals[key].extend(cal for _ in ws)
    return windows, cals


def make_model():
    torch.manual_seed(17)
    model = CANQwenModel(load_qwen35_backbone(config=build_compact_qwen35_config(hidden_size=64)),
        build_offline_tokenizer(), CANBridgeConfig(d_can=64, num_heads=4, ffn_intermediate_size=128, dropout=0.),
        lora_config=LoRASetupConfig(r=4, lora_alpha=8, lora_dropout=0.))
    model.compact_base_seed = 17
    return model.to(DEVICE)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_losses_weighting_padding_and_joint(dtype):
    logits = torch.tensor([[[2., -1.], [-1., 2.], [.5, -.5], [0., 0.]]], dtype=dtype, requires_grad=True)
    labels = torch.tensor([[-100, 1, 1, -100]])
    weights = torch.tensor([[0., 3., 1., 0.]])
    actual = weighted_causal_lm_loss(logits, labels, weights)
    terms = F.cross_entropy(logits[0, :2].float(), labels[0, 1:3], reduction="none")
    torch.testing.assert_close(actual, (3 * terms[0] + terms[1]) / 4)
    assert actual > weighted_causal_lm_loss(logits, labels)
    gradient = torch.autograd.grad(actual, logits, retain_graph=True)[0]
    plain_gradient = torch.autograd.grad(weighted_causal_lm_loss(logits, labels), logits)[0]
    torch.testing.assert_close(gradient[0, 0].float() / plain_gradient[0, 0].float(), torch.full((2,), 1.5), rtol=.02, atol=.02)
    assert weighted_causal_lm_loss(logits, torch.full_like(labels, -100)).item() == 0
    empty_loss = weighted_causal_lm_loss(logits, torch.full_like(labels, -100))
    assert not torch.autograd.grad(empty_loss, logits)[0].any()
    # Cross multiple 256-token chunks with masked prompts/padding and nonuniform weights.
    generator = torch.Generator().manual_seed(17)
    chunk_logits = torch.randn(2, 390, 17, generator=generator, dtype=dtype, requires_grad=True)
    chunk_labels = torch.randint(17, (2, 390), generator=generator)
    chunk_labels[:, :19] = -100
    chunk_labels[:, ::7] = -100
    chunk_weights = torch.rand(2, 390, generator=generator)
    chunk_weights[:, ::11] = 0
    targets = chunk_labels[:, 1:]
    valid = targets != -100
    assert valid.sum() > 512
    reference_terms = F.cross_entropy(chunk_logits[:, :-1].float()[valid], targets[valid], reduction="none")
    active_weights = chunk_weights[:, 1:][valid]
    reference = (reference_terms * active_weights).sum() / active_weights.sum().clamp_min(1.)
    chunked = weighted_causal_lm_loss(chunk_logits, chunk_labels, chunk_weights)
    torch.testing.assert_close(chunked, reference)
    actual_gradient = torch.autograd.grad(chunked, chunk_logits, retain_graph=True)[0]
    expected_gradient = torch.autograd.grad(reference, chunk_logits)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient)
    f = torch.tensor([[2., -1., 1000.]], dtype=dtype, requires_grad=True)
    y, mask = torch.tensor([[1., 0., 1.]]), torch.tensor([[True, True, False]])
    loss = masked_frame_focal_loss(f, y, mask)
    torch.testing.assert_close(loss, masked_frame_focal_loss(f[:, :2], y[:, :2], mask[:, :2]))
    loss.backward()
    assert f.grad[0, 2] == 0
    out = SimpleNamespace(logits=logits, win_logit=torch.zeros(1, dtype=dtype),
        attack_type_logits=torch.zeros(1, 6, dtype=dtype), frame_logits=f)
    batch = dict(labels=labels, loss_weights=weights, win_labels=torch.ones(1),
                 attack_type_labels=torch.ones(1, dtype=torch.long), frame_labels=y, frame_mask=mask)
    assert all(torch.isfinite(v) for v in compute_joint_can_llm_loss(out, batch).values())
    assert masked_frame_focal_loss(f, y, torch.zeros_like(mask)) == 0


def test_metrics_and_random():
    random = RandomBaseline()
    assert random.analytical_roc_auc() == .5
    assert random.analytical_coinflip_f1(.2) == pytest.approx(.4 / .7)
    assert random.analytical_prevalence_matched_f1(.2) == .2
    m = compute_window_metrics([0, 0, 1, 1], [.1, .7, .8, .9])
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 1, 0)
    assert m["f1"] == .8 and m["roc_auc"] == 1.
    assert compute_window_metrics([0, 0], [.1, .2])["roc_auc"] is None
    f = compute_frame_localization_metrics([[0, 1, 1]], [[0, 1, 0]], [[1, 1, 0]])
    assert f["frame_f1"] == f["frame_iou"] == 1.


def test_threshold_selection_and_config_defaults(tmp_path):
    # F1=.8 at zero FPR takes priority over higher F1 with a false alarm.
    threshold, metrics = select_threshold([0, 0, 1, 1, 1], [.1, .6, .5, .8, .9], 0.)
    assert threshold == .8 and metrics["f1"] == .8 and metrics["fpr"] == 0.
    threshold, metrics = select_threshold([0, 0, 1, 1], [.1, .3, .2, .9], 0.)
    assert threshold == .2 and metrics["f1"] == .8
    a, b = TrainingConfig(), TrainingConfig()
    a.loss_weights.lm_weight = 3.
    a.stage1.epochs = 9
    assert b.loss_weights.lm_weight == 1. and b.stage1.epochs == 1
    path = tmp_path / "config.yaml"
    path.write_text("stage1:\n  stage: 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mismatching"):
        TrainingConfig.from_yaml(path)


def test_explanation_fallback_does_not_count_as_llm_success(split_data):
    windows, cals = split_data
    window = windows["test"][0]
    alert = AlertOutput(alert=False, severity="none", attack_type="Normal", confidence=.9,
        anomalous_frame_indices=[], target_can_ids=[], forensic_summary="No alert.")
    fallback = DualPathPrediction(alert, {}, True, "not JSON", True)
    checks = evaluate_explanation_consistency(window, cals["test"][0], fallback)
    assert checks["used_llm"] and not checks["json_valid"] and not checks["schema_valid"]
    valid = DualPathPrediction(alert, {}, True, alert.model_dump_json(), False)
    assert all(evaluate_explanation_consistency(window, cals["test"][0], valid).values())


def test_data_copy_calibration_and_statistical_generalization(split_data, sessions):
    windows, cals = split_data
    before = [c.to_json() for c in cals["train"]]
    ws, cs = prepare_supervised_window_dataset(windows["train"], cals["train"], seed=7)
    assert any(w.is_attack.any() for w in ws) and not any(w.is_attack.any() for w in windows["train"])
    assert before == [c.to_json() for c in cals["train"]]
    stat = StatEntropyIDS().fit(windows["train"], cals["train"], seed=7)
    cal, frames = split_normal_preamble(sessions["Spark"])
    test = list(extract_sliding_windows(frames, stride=64))[:20]
    test, tc = ensure_labeled_evaluation_windows(test, cal, seed=15)
    p = stat.predict(test, tc)
    metrics = compute_window_metrics([w.is_attack.any() for w in test], p["win_probs"])
    assert metrics["roc_auc"] > .80
    random = compute_window_metrics([w.is_attack.any() for w in test], RandomBaseline().predict(test, seed=7)["win_probs"])
    assert metrics["f1"] > random["f1"]
    normal = StatEntropyIDS(construct_twins_if_needed=False).fit(windows["train"], cals["train"])
    assert np.isfinite(normal.predict(test, tc)["win_probs"]).all()
    test2, tc2 = ensure_labeled_evaluation_windows(test, tc, seed=999)
    assert len(test2) == len(test) and tc2[0].to_json() == tc[0].to_json()
    test2[0].payload[:] = 0
    assert not np.array_equal(test2[0].payload, test[0].payload)


@pytest.fixture(scope="module")
def trained_model(split_data, tmp_path_factory):
    windows, cals = split_data
    model = make_model()
    root = tmp_path_factory.mktemp("curriculum")
    config = TrainingConfig(output_root=str(root), mixed_precision="bf16", gradient_checkpointing=True)
    # Seen-vehicle curriculum includes every attack type and both training cars.
    for stage in (1, 2, 3):
        setattr(config, f"stage{stage}", StageHyperparameters(stage, epochs=15, max_steps={1: 12, 2: 120, 3: 80}[stage],
            batch_size=1, grad_accum_steps=3, samples_per_epoch=70, bridge_lr=2e-3,
            lora_lr=1e-3, permutation_probability=.65, clock_probability=.5))
    trainer = ThreeStageTrainer(model, windows["train"], windows["val"], cals["train"], config,
                               val_calibrator=cals["val"])
    summary = trainer.run_full_curriculum()
    return model, trainer, summary, root


def test_three_stage_curriculum_grounding_and_export(trained_model):
    model, trainer, summary, root = trained_model
    assert [s["stage"] for s in summary["stages"]] == [1, 2, 3]
    assert summary["stages"][0]["parameter_summary"]["qwen"]["trainable"] == 0
    for stage in summary["stages"]:
        assert np.mean([s["total_loss"] for s in stage["steps"][-4:]]) < np.mean([s["total_loss"] for s in stage["steps"][:4]])
        assert np.isfinite(stage["modality_grounding_delta"])
        if stage["stage"] > 1:
            assert stage["parameter_summary"]["qwen"]["trainable"] > 0
    assert summary["stages"][-1]["modality_grounding_delta"] > 0
    assert all(p.requires_grad == ("lora_" in n) for n, p in model.qwen.named_parameters())
    assert all(p.requires_grad for p in model.can_bridge.parameters())
    assert summary["calibration"]["window_threshold"] == model.calibration_thresholds["window_threshold"]
    assert summary["calibration"]["window_metrics"]["tp"] + summary["calibration"]["window_metrics"]["fn"] > 0
    checkpoint = Path(summary["checkpoint_dir"])
    assert all(p.stat().st_size < 40 * 1024 * 1024 for p in checkpoint.iterdir())
    assert summary["export"]["contains_frozen_base_weights"] is False
    assert (root / "reports/local_smoke/training_history.json").is_file()
    clone = make_model()
    report = load_git_portable_checkpoint(clone, checkpoint)
    assert report["missing_keys"] == report["unexpected_keys"] == []


@pytest.mark.parametrize("cls", [ResCNNBiLSTMIDS, PureCANTransformerIDS])
def test_neural_baselines(cls, split_data):
    windows, cals = split_data
    torch.manual_seed(7)
    model = cls().fit_supervised(windows["train"][:3], windows["val"][:2], cals["train"][:3],
        epochs=3, batch_size=8, val_calibrator=cals["val"][:2], seed=7)
    prediction = model.predict(windows["test"], cals["test"])
    assert len(prediction["win_probs"]) == len(windows["test"])
    assert np.isfinite(prediction["win_probs"]).all()
    assert model.history[-1] < model.history[0]
    batch = {k: v.to(DEVICE) for k, v in feature_tensors(windows["test"][:2], cals["test"][:2]).items()}
    output = model(batch)
    assert output.frame_logits.shape == (2, 64) and output.attack_type_logits.shape == (2, 6)


def test_benchmark_reports(trained_model, split_data, sessions, tmp_path):
    model = trained_model[0]
    windows, cals = split_data
    report = run_single_dataset_benchmark(model, windows["train"][:3], windows["val"][:2], windows["test"][:5],
        {k: cals[k][:n] for k, n in (("train", 3), ("val", 2), ("test", 5))}, baseline_epochs=2,
        llm_sample_limit=2, output_dir=tmp_path, seed=7)
    assert set(report["models"]) == {"CANQwenModel", "RandomBaseline", "StatEntropyIDS", "ResCNNBiLSTMIDS", "PureCANTransformerIDS"}
    explanation = report["models"]["CANQwenModel"]["explanation"]
    assert explanation["sample_count"] == 2 and explanation["used_llm"] == 1.
    for sample in explanation["samples"]:
        assert sample["json_valid"] == sample["schema_valid"]
    lovo = run_lovo_unseen_vehicle_benchmark(model, sessions, "Spark", baseline_epochs=8,
        llm_sample_limit=0, window_stride=64, output_dir=tmp_path, seed=7)
    assert lovo["fit_vehicles"] == lovo["validation_vehicles"] == ["Sonata", "Soul"]
    assert lovo["test_vehicles"] == ["Spark"]
    assert set(lovo["modes"]) == {"calibrated_5s", "cold_start_0s"}
    stat = lovo["modes"]["calibrated_5s"]["models"]["StatEntropyIDS"]
    assert stat["roc_auc"] > .8 and stat["beats_random_f1"]
    qwen = lovo["modes"]["calibrated_5s"]["models"]["CANQwenModel"]
    assert qwen["roc_auc"] > .8 and qwen["beats_random_f1"]
    for mode in lovo["modes"].values():
        assert mode["models"]["RandomBaseline"]["analytical"]["roc_auc"] == .5
        # Cold start is an ablation: report a measured tie/loss honestly. The
        # calibrated unseen-vehicle F1 gate above remains mandatory.
        qwen_metrics = mode["models"]["CANQwenModel"]
        assert qwen_metrics["beats_random_f1"] == (qwen_metrics["f1"] > mode["models"]["RandomBaseline"]["f1"])
        assert qwen_metrics["beats_random_auc"] == (qwen_metrics["roc_auc"] > .5)
    for stem in ("single_dataset_report", "lovo_Spark_report"):
        assert json.loads((tmp_path / f"{stem}.json").read_text(encoding="utf-8"))
        assert "RandomBaseline" in (tmp_path / f"{stem}.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("task", ["T1_detect_localize_json", "T2_protocol_semantic_explain"])
@pytest.mark.parametrize("saved_calibrator", [False, True])
def test_infer_cli_calibrator_and_task_type(tmp_path, capsys, monkeypatch, sessions, task, saved_calibrator):
    import can_llm_ids.cli.main as cli
    cal, traffic = split_normal_preamble(sessions["Sonata"])
    path = tmp_path / "calibrator.json"
    cal.to_json(path)
    calls = []
    def predict(window, received_cal, **kwargs):
        calls.append((received_cal, kwargs))
        return SimpleNamespace(alert=AlertOutput(alert=False, severity="none", attack_type="Normal",
            confidence=1., anomalous_frame_indices=[], target_can_ids=[], forensic_summary="Normal."),
            raw_text="Protocol explanation.", used_llm=True, used_fallback=False)
    monkeypatch.setattr(cli, "_model", lambda args: SimpleNamespace(predict_and_explain=predict))
    monkeypatch.setattr(cli, "_read_frames", lambda *args: traffic)
    args = ["infer", "--input", "recording.csv", "--task-type", task]
    if saved_calibrator:
        args.extend(["--calibrator", str(path)])
    assert main(args) == 0
    received, kwargs = calls[0]
    assert received.mode == (cal.mode if saved_calibrator else OnlineVehicleCalibrator.uncalibrated().mode)
    assert kwargs == dict(task_type=task, force_explain=True, max_new_tokens=640, user_prompt=None)
    assert json.loads(capsys.readouterr().out)["raw_llm_explanation"] == "Protocol explanation."
    defaults = cli._parser().parse_args(["infer", "--input", "recording.csv"])
    assert defaults.task_type == "T1_detect_localize_json" and defaults.calibrator is None


@pytest.mark.parametrize("format, log", [
    ("socketcan", "(0.000) can0 123#0102030405060708\n(0.010) can0 123#0102030405060709\n"),
    ("csv", "timestamp,can_id,data\n0.000,123,0102030405060708\n0.010,123,0102030405060709\n"),
    ("hcrl", "0.000,123,8,01,02,03,04,05,06,07,08,R\n0.010,123,8,01,02,03,04,05,06,07,09,R\n"),
])
def test_infer_stdin_and_question(format, log, capsys, monkeypatch):
    import can_llm_ids.cli.main as cli
    question = "请分析周期与载荷变化，并说明证据不足之处。"
    def predict(window, cal, **kwargs):
        assert len(window) == 2
        assert list(window.arbitration_ids) == [0x123, 0x123]
        assert window[1].data == bytes.fromhex("0102030405060709")
        assert kwargs["user_prompt"] == question
        return SimpleNamespace(alert=AlertOutput(alert=False, severity="none", attack_type="Normal",
            confidence=1., anomalous_frame_indices=[], target_can_ids=[], forensic_summary="Normal."),
            raw_text="Explanation.", used_llm=True, used_fallback=False)
    monkeypatch.setattr(cli.sys, "stdin", io.StringIO(log))
    monkeypatch.setattr(cli, "_model", lambda args: SimpleNamespace(predict_and_explain=predict))
    assert main(["infer", "--input", "-", "--format", format, "--prompt", question]) == 0
    assert json.loads(capsys.readouterr().out)["used_llm"] is True


@pytest.mark.parametrize("log, prompt, message", [
    ("", "Analyze", "at least one valid frame"),
    ("(0.000) can0 123#01\n", "  ", "--prompt must not be empty"),
    ("invalid record\n", "Analyze", "unsupported record"),
])
def test_infer_invalid_stdin_before_model_loading(log, prompt, message, monkeypatch, capsys):
    import can_llm_ids.cli.main as cli
    monkeypatch.setattr(cli.sys, "stdin", io.StringIO(log))
    def unexpected_load(args):
        pytest.fail("invalid input must fail before loading model weights")
    monkeypatch.setattr(cli, "_model", unexpected_load)
    with pytest.raises(SystemExit) as exc:
        main(["infer", "--input", "-", "--format", "socketcan", "--prompt", prompt])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_cli_end_to_end(tmp_path, capsys):
    data, artifacts, reports = tmp_path / "data", tmp_path / "artifacts", tmp_path / "reports"
    assert main(["prepare-data", "--synthetic-vehicles", "Sonata,Soul,Spark", "--duration-sec", "12", "--output-dir", str(data)]) == 0
    manifest = json.loads((data / "manifest.json").read_text())
    assert len(manifest["vehicles"]) == 3
    config = tmp_path / "training.yaml"
    config.write_text("gradient_checkpointing: true\n" + "\n".join(
        f"stage{s}:\n  epochs: 1\n  max_steps: 1\n  batch_size: 2\n  grad_accum_steps: 1\n  samples_per_epoch: 2" for s in (1, 2, 3)))
    assert TrainingConfig.from_yaml(config).stage3.max_steps == 1
    assert main(["train", "--compact-qwen", "--data-dir", str(data), "--max-windows", "1", "--config", str(config),
                 "--output-root", str(artifacts), "--run-id", "cli_test"]) == 0
    checkpoint = artifacts / "exported_adapters/cli_test"
    assert main(["verify-export", "--compact-qwen", "--checkpoint-dir", str(checkpoint)]) == 0
    common = ["--compact-qwen", "--checkpoint-dir", str(checkpoint), "--data-dir", str(data), "--output-dir", str(reports),
              "--no-baselines", "--llm-sample-limit", "0"]
    assert main(["eval-single", *common, "--max-windows", "5"]) == 0
    assert main(["eval-lovo", *common, "--held-out-vehicle", "Spark", "--window-stride", "256"]) == 0
    assert main(["infer", "--compact-qwen", "--checkpoint-dir", str(checkpoint), "--synthetic-demo", "--attack", "A5", "--max-new-tokens", "2"]) == 0
    assert "raw_llm_explanation" in capsys.readouterr().out
    assert (reports / "lovo_Spark_report.md").is_file()
    with pytest.raises(SystemExit) as error:
        main(["verify-export", "--compact-qwen", "--checkpoint-dir", str(checkpoint), "--max-shard-mb", "0.001"])
    assert error.value.code == 2


def test_hcrl_multi_recording_cli_and_model_config(tmp_path, capsys):
    from can_llm_ids.cli.main import _load_data, _parser, _model_configs, _recording_lovo_windows, _read_frames
    from can_llm_ids.schema import AttackType
    source, prepared = tmp_path / "hcrl", tmp_path / "prepared"
    stems = ("normal", "DoS_dataset", "Fuzzy_dataset", "Malfunction_dataset")
    expected = (AttackType.NORMAL, AttackType.DOS, AttackType.FUZZY, AttackType.MASQUERADE)
    for vehicle_index, vehicle in enumerate(("Sonata", "Soul")):
        directory = source / vehicle
        directory.mkdir(parents=True)
        for recording, stem in enumerate(stems):
            # Every independent recording restarts its clock at zero and uses
            # a distinct ID: a bridged window would expose two IDs or a time reset.
            can_id = 0x100 + vehicle_index * 0x100 + recording
            lines = [f"{i * .01:.3f},{can_id:03X},8,00,00,00,00,00,00,{i % 16:02X},00,"
                     + ("T" if recording and i % 17 == 0 else "R") for i in range(1500)]
            (directory / f"{stem}.csv").write_text("\n".join(lines), encoding="utf-8")
    assert main(["prepare-data", "--input", str(source), "--format", "hcrl", "--output-dir", str(prepared)]) == 0
    manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["vehicles"]) == {"Sonata", "Soul"}
    for entry in manifest["vehicles"].values():
        assert entry["calibration_recording"] == "normal.csv"
        assert entry["calibration"] == "calibrated" and len(entry["recordings"]) == 4
    args = _parser().parse_args(["train", "--data-dir", str(prepared), "--compact-qwen"])
    windows, calibrators, sessions = _load_data(args)
    for key, ws in windows.items():
        assert len(calibrators[key]) == len(ws)
        assert all(len(np.unique(w.arbitration_ids)) == 1 and np.all(np.diff(w.timestamps) >= 0) for w in ws)
    for vehicle, session in sessions.items():
        assert len(session["calibrator"].stats) == 1  # only normal.csv preamble
        for recording in session["recordings"]:
            index = stems.index(Path(recording["name"]).stem)
            labels = {f.attack_type for f in recording["frames"] if f.is_attack}
            assert labels == ({expected[index]} if index else set())
            assert recording["traffic"][0].timestamp == (5. if index == 0 else 0.)
    fold, _ = _recording_lovo_windows(sessions, "Soul", 32)
    for split, ws in fold.items():
        assert all(len(np.unique(w.arbitration_ids)) == 1 for w in ws)
        assert all((w.arbitration_ids[0] >= 0x200) == (split == "test") for w in ws)
    # Independent guarded train/validation split for every seen recording.
    for can_id in (0x100, 0x101, 0x102, 0x103):
        train = [w for w in fold["train"] if w.arbitration_ids[0] == can_id]
        val = [w for w in fold["val"] if w.arbitration_ids[0] == can_id]
        assert min(w.timestamps[0] for w in val) - max(w.timestamps[-1] for w in train) >= .64
    mapping = f"Sonata={source / 'Sonata'},Soul={source / 'Soul'}"
    mapped = tmp_path / "mapped"
    assert main(["prepare-data", "--input", mapping, "--format", "hcrl", "--output-dir", str(mapped)]) == 0
    assert set(json.loads((mapped / "manifest.json").read_text())["vehicles"]) == {"Sonata", "Soul"}
    single = tmp_path / "single"
    assert main(["prepare-data", "--input", str(source / "Sonata/DoS_dataset.csv"), "--format", "hcrl",
                 "--attack-type", "Replay", "--output-dir", str(single)]) == 0
    rows = json.loads((single / "vehicle_000/session.json").read_text())
    assert {r["attack_type"] for r in rows if r["is_attack"]} == {"Replay"}
    assert any(f.attack_type == AttackType.MASQUERADE for f in _read_frames(source / "Sonata/Malfunction_dataset.csv", "hcrl"))
    config = tmp_path / "model.yaml"
    config.write_text("bridge:\n  d_can: 32\n  num_heads: 4\n  ffn_intermediate_size: 64\nlora:\n  r: 2\n  lora_alpha: 4\n  target_modules: [q_proj, v_proj]\n", encoding="utf-8")
    args = _parser().parse_args(["train", "--model-config", str(config), "--compact-qwen"])
    bridge, lora = _model_configs(args.model_config, compact=True)
    assert bridge.d_can == 32 and bridge.num_layers == 4 and bridge.d_llm == 64
    assert lora.r == 2 and lora.lora_alpha == 4 and lora.target_modules == ("q_proj", "v_proj")
    capsys.readouterr()


@pytest.mark.parametrize("device,quantized", [("cuda", False), ("cpu", False), ("cuda", True)])
def test_pretrained_loading_dtype_and_modelscope_fallback(monkeypatch, device, quantized):
    import sys
    import transformers
    import can_llm_ids.cli.main as cli
    calls, snapshots = [], []
    tokenizer = SimpleNamespace(pad_token_id=0)
    def load_tokenizer(name):
        calls.append(name)
        if len(calls) == 1:
            raise OSError("HF unavailable in this offline test")
        return tokenizer
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", load_tokenizer)
    def download(name):
        snapshots.append(name)
        return "local-modelscope-snapshot"
    monkeypatch.setitem(sys.modules, "modelscope", SimpleNamespace(snapshot_download=download))
    backbone_calls = []
    def load_backbone(name, **kwargs):
        backbone_calls.append((name, kwargs))
        return object()
    monkeypatch.setattr(cli, "load_qwen35_backbone", load_backbone)
    destinations = []
    monkeypatch.setattr(cli, "CANQwenModel", lambda *a, **kw: SimpleNamespace(to=lambda d: destinations.append(d)))
    args = cli._parser().parse_args(["train", "--base-model", "Qwen/Qwen3.5-2B", "--device", device]
                                    + (["--load-in-4bit"] if quantized else []))
    cli._model(args)
    assert snapshots == ["Qwen/Qwen3.5-2B"] and calls[-1] == "local-modelscope-snapshot"
    options = backbone_calls[0][1]
    assert options["allow_modelscope_fallback"] is True
    if device == "cuda" and not quantized:
        assert options["dtype"] == torch.bfloat16
    else:
        assert "dtype" not in options
    assert ("device_map" in options) == quantized
    assert destinations == ([] if quantized else [device])
