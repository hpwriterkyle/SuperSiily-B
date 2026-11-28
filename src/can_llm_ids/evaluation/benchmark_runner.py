"""Single-dataset and held-out-vehicle evaluation with disjoint provenance."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from .metrics import compute_window_metrics, compute_frame_localization_metrics, evaluate_explanation_consistency, select_threshold
from ..data.augmentations import CounterfactualTwinEngine, HardBenignTransientTwin
from ..data.splitter import build_lovo_splits, extract_sliding_windows
from ..features.calibrator import OnlineVehicleCalibrator
from ..schema import AttackType
from ..models.baselines import (RandomBaseline, StatEntropyIDS, ResCNNBiLSTMIDS, PureCANTransformerIDS,
                               matching_calibrators, feature_tensors)


def ensure_labeled_evaluation_windows(windows, calibrator=None, *, seed=0):
    """Two benign windows and one rotating A1..A5 twin per normal source.

    This deliberately retains untouched and difficult benign traffic. Inputs
    with real attack labels are copied verbatim, including single-class slices.
    """
    windows = list(windows)
    if not windows:
        raise ValueError("evaluation windows cannot be empty")
    cals = matching_calibrators(windows, calibrator)
    if any(w.is_attack.any() for w in windows):
        return [w.copy() for w in windows], cals
    result, paired = [], []
    engine, benign = CounterfactualTwinEngine(seed=seed), HardBenignTransientTwin(seed=seed)
    failures = []
    for index, (w, cal) in enumerate(zip(windows, cals)):
        result.append(w.copy())
        paired.append(cal.copy())
        try:
            try:
                hard = benign.generate(w, calibrator=cal)
            except ValueError:
                hard = benign.generate(w, calibrator=cal, acceleration=False)
            result.append(hard)
            paired.append(cal.copy())
        except ValueError as exc:
            failures.append(str(exc))
        try:
            twin = engine.generate(w, tuple(engine.attack_types)[index % 5], calibrator=cal)
            result.append(twin)
            paired.append(cal.copy())
        except ValueError as exc:
            failures.append(str(exc))
    if not any(w.is_attack.any() for w in result):
        raise ValueError("cannot construct attack evaluation windows: " + "; ".join(failures[:3]))
    if failures:
        import warnings
        warnings.warn(f"Skipped {len(failures)} unsupported evaluation twins: {failures[0]}", RuntimeWarning, stacklevel=2)
    return result, paired


def predict_can_windows(model, windows, calibrator=None, batch_size=32):
    cals = matching_calibrators(windows, calibrator)
    device = next(model.can_bridge.parameters()).device
    wp, fp = [], []
    for start in range(0, len(windows), batch_size):
        subset = windows[start:start + batch_size]
        batch = {k: v.to(device) for k, v in feature_tensors(subset, cals[start:start + batch_size], model.can_bridge.config.window_size).items()}
        output = model.predict_fast(batch)
        wp.extend(output["win_probability"].cpu().tolist())
        fp.extend(row[:len(w)].cpu().numpy() for row, w in zip(output["frame_probabilities"], subset))
    return dict(win_probs=np.asarray(wp), frame_probs=fp, **model.calibration_thresholds)


def _score(windows, prediction):
    metrics = compute_window_metrics([w.is_attack.any() for w in windows], prediction["win_probs"], prediction.get("window_threshold", .5))
    metrics.update(compute_frame_localization_metrics([w.is_attack for w in windows], prediction["frame_probs"],
        [np.ones(len(w), bool) for w in windows], prediction.get("frame_threshold", .5)))
    metrics.update(window_threshold=float(prediction.get("window_threshold", .5)), frame_threshold=float(prediction.get("frame_threshold", .5)))
    return metrics


def _llm_audit(model, windows, cals, limit, seed):
    rng = np.random.default_rng(seed)
    pools = [np.array([i for i, w in enumerate(windows) if bool(w.is_attack.any()) == flag]) for flag in (False, True)]
    for pool in pools:
        rng.shuffle(pool)
    indices = []
    while len(indices) < min(max(0, limit), len(windows)):
        for j in range(2):
            if len(pools[j]) and len(indices) < limit:
                indices.append(int(pools[j][0]))
                pools[j] = pools[j][1:]
    records, true, predicted, valid = [], [], [], []
    for i in indices:
        w = windows[i]
        prediction = model.predict_and_explain(w, cals[i], force_explain=True, max_new_tokens=640)
        checks = evaluate_explanation_consistency(w, cals[i], prediction)
        mask = np.zeros(len(w), bool)
        if checks["json_valid"]:
            mask[prediction.alert.anomalous_frame_indices] = True
        true.append(w.is_attack)
        predicted.append(mask)
        valid.append(np.ones(len(w), bool))
        records.append(dict(window_index=i, **checks, raw_text=prediction.raw_text,
                            alert=prediction.alert.model_dump(mode="json")))
    keys = ("used_llm", "json_valid", "schema_valid", "index_in_bounds", "target_id_consistent", "alert_label_matches_truth")
    rates = {k: float(np.mean([r[k] for r in records])) if records else None for k in keys}
    localization = compute_frame_localization_metrics(true, predicted, valid)
    return dict(sample_count=len(records), **rates, llm_frame_iou=localization["frame_iou"] if records else None,
                localization=localization, samples=records)


def _fit_baselines(train, val, train_cals, val_cals, epochs, seed):
    stat = StatEntropyIDS().fit(train, train_cals, seed=seed)
    vw, vc = ensure_labeled_evaluation_windows(val, val_cals, seed=seed + 1)
    p = stat.predict(vw, vc)
    stat.window_threshold, _ = select_threshold([w.is_attack.any() for w in vw], p["win_probs"])
    stat.frame_threshold, _ = select_threshold(np.concatenate([w.is_attack for w in vw]), np.concatenate(p["frame_probs"]))
    result = {"StatEntropyIDS": stat}
    for cls in (ResCNNBiLSTMIDS, PureCANTransformerIDS):
        torch.manual_seed(seed)
        result[cls.__name__] = cls().fit_supervised(train, vw, train_cals, epochs=epochs, seed=seed, val_calibrator=vc)
    return result


def _evaluate(model, windows, cals, baselines, limit, seed):
    result = {"CANQwenModel": _score(windows, predict_can_windows(model, windows, cals))}
    result["CANQwenModel"]["explanation"] = _llm_audit(model, windows, cals, limit, seed)
    random = _score(windows, RandomBaseline().predict(windows, seed=seed))
    p = random["prevalence"]
    random["analytical"] = dict(roc_auc=.5, coinflip_f1=RandomBaseline.analytical_coinflip_f1(p),
                                prevalence_matched_f1=RandomBaseline.analytical_prevalence_matched_f1(p))
    random["monte_carlo"] = {k: random[k] for k in ("f1", "roc_auc", "fpr", "precision", "recall")}
    result["RandomBaseline"] = random
    for name, baseline in baselines.items():
        result[name] = _score(windows, baseline.predict(windows, cals))
    for row in result.values():
        row["beats_random_auc"] = bool(row["roc_auc"] is not None and row["roc_auc"] > .5)
        row["beats_random_f1"] = bool(row["f1"] > random["f1"])
        row["beats_random_analytical_f1"] = bool(row["f1"] > random["analytical"]["coinflip_f1"])
    return result


def _write_report(report, output_dir, stem):
    if output_dir is None:
        return
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{stem}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    lines = [f"# {stem}", "", "Synthetic twins are evaluation fixtures, not evidence of real-world SOTA accuracy.", "",
             "| Mode | Model | F1 | ROC-AUC | FPR | Frame IoU | Beats random F1 |", "|---|---|---:|---:|---:|---:|---|"]
    modes = report.get("modes", {"single": report})
    for mode, entry in modes.items():
        for name, m in entry["models"].items():
            auc = "undefined" if m["roc_auc"] is None else f'{m["roc_auc"]:.4f}'
            lines.append(f'| {mode} | {name} | {m["f1"]:.4f} | {auc} | {m["fpr"]:.4f} | {m["frame_iou"]:.4f} | {m["beats_random_f1"]} |')
        analytical = entry["models"]["RandomBaseline"]["analytical"]
        lines.extend(["", f"{mode} random analytical references: `{json.dumps(analytical)}`", ""])
    (directory / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_single_dataset_benchmark(model, train_windows, val_windows, test_windows, calibrator=None, *,
                                 run_baselines=True, baseline_epochs=8, llm_sample_limit=16, output_dir=None, seed=0):
    # A split mapping allows different lengths and vehicle-specific calibrators.
    if isinstance(calibrator, dict):
        train_cal, val_cal, test_cal = (calibrator.get(k) for k in ("train", "val", "test"))
    else:
        train_cal = val_cal = test_cal = calibrator
    windows, cals = ensure_labeled_evaluation_windows(test_windows, test_cal, seed=seed + 2)
    baselines = _fit_baselines(train_windows, val_windows, train_cal, val_cal, baseline_epochs, seed) if run_baselines else {}
    report = dict(evaluation="single_dataset", seed=seed, test_windows=len(windows),
        models=_evaluate(model, windows, cals, baselines, llm_sample_limit, seed))
    _write_report(report, output_dir, "single_dataset_report")
    return report


def split_normal_preamble(frames):
    """Reserve a complete initial 5s interval; do not select normals from future data.

    The known-normal precondition is validated, then labels are removed before
    fitting. Sessions starting with attacks require an external normal preamble.
    """
    frames = list(frames)
    if not frames:
        raise ValueError("empty vehicle session")
    cutoff = frames[0].timestamp + 5.
    preamble = [f for f in frames if f.timestamp < cutoff]
    remaining = [f for f in frames if f.timestamp >= cutoff]
    if not remaining or any(f.is_attack for f in preamble):
        raise ValueError("a known-normal initial 5s preamble and subsequent evaluation traffic are required")
    unlabeled = [replace(f, is_attack=False, attack_type=AttackType.NORMAL) for f in preamble]
    return OnlineVehicleCalibrator(5.).fit(unlabeled), remaining


def run_lovo_unseen_vehicle_benchmark(model, vehicle_sessions, held_out_vehicle, *, run_baselines=True,
        baseline_epochs=8, llm_sample_limit=12, window_stride=32, output_dir=None, seed=0):
    # Preambles are removed before chronological train/validation partitioning.
    calibrators, traffic = {}, {}
    for name, frames in vehicle_sessions.items():
        calibrators[name], traffic[name] = split_normal_preamble(frames)
    splits = build_lovo_splits(traffic, held_out_vehicle)
    windows, paired = {}, {}
    for split in ("train", "val", "test"):
        windows[split], paired[split] = [], []
        for vehicle, frames in splits[split].items():
            ws = list(extract_sliding_windows(frames, stride=window_stride))
            windows[split].extend(ws)
            paired[split].extend(calibrators[vehicle] for _ in ws)
        if not windows[split]:
            raise ValueError(f"LOVO {split} has no full windows after preamble and guard gaps")
    baselines = _fit_baselines(windows["train"], windows["val"], paired["train"], paired["val"], baseline_epochs, seed) if run_baselines else {}
    test, calibrated = ensure_labeled_evaluation_windows(windows["test"], paired["test"], seed=seed + 2)
    report = dict(evaluation="lovo", held_out_vehicle=held_out_vehicle, seen_vehicles=sorted(splits["train"]), seed=seed,
        model_training_provenance="Caller must supply a checkpoint trained only on seen vehicles; runner never fits Qwen.",
        fit_vehicles=sorted(splits["train"]), validation_vehicles=sorted(splits["val"]), test_vehicles=[held_out_vehicle],
        modes={})
    for mode, cals in (("calibrated_5s", calibrated), ("cold_start_0s", matching_calibrators(test))):
        report["modes"][mode] = dict(test_windows=len(test), models=_evaluate(model, test, cals, baselines, llm_sample_limit, seed))
    safe_vehicle = "".join(c if c.isalnum() or c in "-_" else "_" for c in held_out_vehicle)
    _write_report(report, output_dir, f"lovo_{safe_vehicle}_report")
    return report
