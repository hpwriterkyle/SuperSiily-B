"""Offline-capable data preparation, curriculum, benchmarking and inference CLI."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import torch
import yaml

from ..data.dataset import build_offline_tokenizer
from ..data.parsers import (parse_hcrl_csv, parse_generic_csv, parse_asc, parse_socketcan, generate_realistic_vehicle_session)
from ..data.splitter import split_session_chronologically, extract_sliding_windows, build_lovo_splits
from ..data.augmentations import CounterfactualTwinEngine
from ..features.calibrator import OnlineVehicleCalibrator
from ..schema import CANFrame, AttackType
from ..models import (CANBridgeConfig, CANQwenModel, LoRASetupConfig, build_compact_qwen35_config,
                     load_qwen35_backbone, load_git_portable_checkpoint)
from ..training import TrainingConfig, StageHyperparameters, ThreeStageTrainer
from ..evaluation.benchmark_runner import split_normal_preamble, run_single_dataset_benchmark, run_lovo_unseen_vehicle_benchmark


def _infer_attack_type(path):
    stem = Path(path).stem.lower()
    for words, kind in ((("dos", "flooding"), AttackType.DOS), (("fuzzy",), AttackType.FUZZY),
                        (("malfunction", "masquerade"), AttackType.MASQUERADE),
                        (("replay",), AttackType.REPLAY), (("gear", "rpm", "spoof"), AttackType.SPOOFING)):
        if any(word in stem for word in words):
            return kind
    return AttackType.SPOOFING


def _read_frames(path, format, attack_type=None):
    parser = {"hcrl": parse_hcrl_csv, "csv": parse_generic_csv, "generic": parse_generic_csv,
              "asc": parse_asc, "socketcan": parse_socketcan}[format]
    options = {"attack_type": AttackType(attack_type) if attack_type else _infer_attack_type(path)} if format == "hcrl" else {}
    return list(parser(sys.stdin if path == "-" else path, **options))


def _recording_paths(source, vehicle_id, format):
    """Discover files without ever concatenating independent acquisition clocks."""
    extensions = {".csv", ".txt"} if format in ("hcrl", "csv", "generic") else {".asc", ".txt"} if format == "asc" else {".log", ".txt"}
    def files(path):
        if path.is_file():
            return [path]
        if not path.is_dir():
            raise ValueError(f"input does not exist: {path}")
        found = sorted((p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in extensions), key=lambda p: str(p).lower())
        if not found:
            raise ValueError(f"no supported recording files in {path}")
        return found
    path = Path(source)
    if not path.exists() and "=" in source:
        result = {}
        for item in source.split(","):
            name, location = item.split("=", 1)
            name = name.strip()
            if not name or name in result:
                raise ValueError("vehicle mappings require distinct nonempty names")
            result[name] = files(Path(location.strip()))
        return result
    if path.is_file():
        return {vehicle_id: [path]}
    if path.is_dir():
        direct = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in extensions]
        if direct:
            return {vehicle_id: sorted(direct, key=lambda p: p.name.lower())}
        children = sorted((p for p in path.iterdir() if p.is_dir()), key=lambda p: p.name.lower())
        result = {}
        for child in children:
            if any(p.is_file() and p.suffix.lower() in extensions for p in child.rglob("*")):
                result[child.name] = files(child)
        if result:
            return result
    raise ValueError(f"no supported recordings at {source}")


def _json_frames(frames):
    return [{**asdict(f), "data": f.data.hex(), "attack_type": f.attack_type.value} for f in frames]


def _frames_json(rows):
    return [CANFrame(**{**row, "data": bytes.fromhex(row["data"])}) for row in rows]


def _synthetic(names="Sonata,Soul,Spark", duration=12., seed=0):
    return {name: generate_realistic_vehicle_session(name, duration, seed=seed) for name in names.split(",") if name}


def _prepare(args):
    if args.synthetic_vehicles:
        sessions = {name: [("synthetic", frames)] for name, frames in _synthetic(args.synthetic_vehicles, args.duration_sec, args.seed).items()}
    else:
        if not args.input:
            raise ValueError("prepare-data requires --input or --synthetic-vehicles")
        sessions = {name: [(p.name, _read_frames(p, args.format, args.attack_type)) for p in paths]
                    for name, paths in _recording_paths(args.input, args.vehicle_id, args.format).items()}
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest = dict(version=2, vehicles={})
    for index, (name, recordings) in enumerate(sessions.items()):
        # Names in the manifest are user-facing; paths use numeric IDs.
        directory = root / f"vehicle_{index:03d}"
        directory.mkdir(exist_ok=True)
        cal, calibration_recording = OnlineVehicleCalibrator.uncalibrated(), None
        # Prefer named normal/free recordings, but validate their actual preamble.
        candidates = sorted(range(len(recordings)), key=lambda i: (not any(word in recordings[i][0].lower() for word in ("normal", "free")), i))
        for candidate in candidates:
            try:
                cal, _ = split_normal_preamble(recordings[candidate][1])
                calibration_recording = candidate
                break
            except ValueError:
                continue
        entries, counts = [], {k: 0 for k in ("train", "val", "test")}
        for recording_index, (recording_name, frames) in enumerate(recordings):
            reserved = recording_index == calibration_recording
            traffic = [f for f in frames if f.timestamp >= frames[0].timestamp + 5.] if reserved else frames
            splits = split_session_chronologically(traffic)
            # Preserve the original single-file layout as well as its CLI syntax.
            recording_dir = directory if len(recordings) == 1 else directory / f"recording_{recording_index:03d}"
            recording_dir.mkdir(exist_ok=True)
            (recording_dir / "session.json").write_text(json.dumps(_json_frames(frames)), encoding="utf-8")
            for split, part in splits.items():
                (recording_dir / f"{split}.json").write_text(json.dumps(_json_frames(part)), encoding="utf-8")
                counts[split] += len(part)
            entries.append(dict(name=recording_name, directory="." if recording_dir == directory else recording_dir.name,
                preamble_reserved=reserved, split_frames={k: len(v) for k, v in splits.items()}))
        if any(not any(entry["split_frames"][split] >= 64 for entry in entries) for split in counts):
            raise ValueError(f"{name}: too short for three splits with 64-frame guards")
        cal.to_json(directory / "calibrator.json")
        manifest["vehicles"][name] = dict(directory=directory.name, split_frames=counts, calibration=cal.mode,
            calibration_recording=recordings[calibration_recording][0] if calibration_recording is not None else None,
            recordings=entries)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _load_data(args):
    windows, cals, sessions = {k: [] for k in ("train", "val", "test")}, {k: [] for k in ("train", "val", "test")}, {}
    if args.data_dir:
        root = Path(args.data_dir)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        for name, entry in manifest["vehicles"].items():
            directory = root / entry["directory"]
            if directory.resolve().parent != root.resolve():
                raise ValueError("invalid data manifest path")
            cal = OnlineVehicleCalibrator.from_json(directory / "calibrator.json")
            recordings = []
            for recording in entry.get("recordings", [dict(name=name, directory=".", preamble_reserved=cal.mode == "calibrated")]):
                recording_dir = directory / recording["directory"]
                if recording_dir.resolve() != directory.resolve() and recording_dir.resolve().parent != directory.resolve():
                    raise ValueError("invalid recording path")
                frames = _frames_json(json.loads((recording_dir / "session.json").read_text(encoding="utf-8")))
                traffic = [f for f in frames if f.timestamp >= frames[0].timestamp + 5.] if recording["preamble_reserved"] else frames
                recordings.append(dict(name=recording["name"], frames=frames, traffic=traffic))
                for split in windows:
                    part = _frames_json(json.loads((recording_dir / f"{split}.json").read_text(encoding="utf-8")))
                    ws = list(extract_sliding_windows(part, stride=args.window_stride))
                    windows[split].extend(ws)
                    cals[split].extend(cal for _ in ws)
            sessions[name] = dict(recordings=recordings, calibrator=cal)
    elif args.synthetic_smoke:
        sessions = _synthetic(seed=args.seed)
        for frames in sessions.values():
            cal, traffic = split_normal_preamble(frames)
            for split, part in split_session_chronologically(traffic).items():
                ws = list(extract_sliding_windows(part, stride=args.window_stride))
                windows[split].extend(ws)
                cals[split].extend(cal for _ in ws)
    else:
        raise ValueError("provide --data-dir or --synthetic-smoke")
    limit = args.max_windows or (2 if args.synthetic_smoke else None)
    if limit:
        for split in windows:
            windows[split], cals[split] = windows[split][:limit], cals[split][:limit]
    if any(not ws for ws in windows.values()):
        raise ValueError("all data splits must contain full windows")
    return windows, cals, sessions


def _model_configs(path=None, *, compact=False):
    bridge = CANBridgeConfig(d_can=64, num_heads=4, ffn_intermediate_size=128, d_llm=64, dropout=0.) if compact else CANBridgeConfig()
    lora = LoRASetupConfig(r=4, lora_alpha=8) if compact else LoRASetupConfig()
    if path:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict) or set(data) - {"bridge", "lora"}:
            raise ValueError("model config supports only bridge and lora mappings")
        if any(not isinstance(value, dict) for value in data.values()):
            raise ValueError("bridge and lora must be mappings")
        try:
            bridge = CANBridgeConfig(**{**asdict(bridge), **data.get("bridge", {})})
            lora_data = {**asdict(lora), **data.get("lora", {})}
            lora_data["target_modules"] = tuple(lora_data["target_modules"])
            lora = LoRASetupConfig(**lora_data)
        except TypeError as exc:
            raise ValueError(f"invalid model configuration: {exc}") from exc
    return bridge, lora


def _model(args):
    checkpoint = Path(args.checkpoint_dir) if getattr(args, "checkpoint_dir", None) else None
    if checkpoint is not None and not checkpoint.is_dir():
        raise ValueError(f"checkpoint directory does not exist: {checkpoint}")
    model_config = getattr(args, "model_config", None)
    if checkpoint and model_config:
        raise ValueError("--model-config applies only when training without --checkpoint-dir")
    bridge, lora = _model_configs(model_config, compact=args.compact_qwen)
    if checkpoint:
        bridge = CANBridgeConfig(**json.loads((checkpoint / "bridge_config.json").read_text(encoding="utf-8")))
    if args.compact_qwen:
        seed = 17
        if checkpoint:
            metadata = json.loads((checkpoint / "export_manifest.json").read_text(encoding="utf-8")).get("extra_metadata", {})
            seed = metadata.get("compact_base_seed")
            if seed is None:
                raise ValueError("compact checkpoint must record compact_base_seed for exact frozen-base reconstruction")
        torch.manual_seed(seed)
        tokenizer = build_offline_tokenizer()
        compact = build_compact_qwen35_config(hidden_size=bridge.d_llm, vocab_size=600)
        if checkpoint and metadata.get("compact_qwen_config"):
            from transformers import Qwen3_5Config
            compact = Qwen3_5Config.from_dict(metadata["compact_qwen_config"])
        backbone = load_qwen35_backbone(config=compact)
    else:
        from transformers import AutoTokenizer
        try:
            tokenizer = AutoTokenizer.from_pretrained(args.base_model)
        except (OSError, ConnectionError):
            from modelscope import snapshot_download
            tokenizer = AutoTokenizer.from_pretrained(snapshot_download(args.base_model))
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        target = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        options = {"device_map": "auto"} if args.load_in_4bit else ({"dtype": torch.bfloat16} if target.type == "cuda" else {})
        backbone = load_qwen35_backbone(args.base_model, load_in_4bit=args.load_in_4bit,
            allow_modelscope_fallback=True, **options)
    model = CANQwenModel(backbone, tokenizer, bridge,
        lora_config=None if checkpoint else lora)
    if args.compact_qwen:
        model.compact_base_seed = seed
    if checkpoint:
        load_git_portable_checkpoint(model, checkpoint)
    if not args.load_in_4bit:
        model.to(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return model


def _recording_lovo_windows(sessions, held_out, stride):
    """Split each seen recording before windowing; test every held-out recording."""
    if held_out not in sessions or len(sessions) < 2:
        raise ValueError("LOVO requires a held-out vehicle and at least one seen vehicle")
    windows = {k: [] for k in ("train", "val", "test")}
    cals = {k: [] for k in windows}
    for vehicle, session in sessions.items():
        for recording in session["recordings"]:
            traffic = recording["traffic"]
            if vehicle == held_out:
                parts = {"test": traffic}
            else:
                # The independent splitter enforces the 64-frame guard for each
                # recording. No fake timestamp offsets or separator frames.
                split = build_lovo_splits({vehicle: traffic, held_out: []}, held_out)
                parts = {key: split[key][vehicle] for key in ("train", "val")}
            for key, frames in parts.items():
                ws = list(extract_sliding_windows(frames, stride=stride))
                windows[key].extend(ws)
                cals[key].extend(session["calibrator"] for _ in ws)
    if any(not ws for ws in windows.values()):
        raise ValueError("LOVO splits need full windows after per-recording guard gaps")
    return windows, cals


def _run_lovo(model, sessions, held_out, args):
    if not isinstance(sessions[held_out], dict):
        return run_lovo_unseen_vehicle_benchmark(model, sessions, held_out,
            run_baselines=not args.no_baselines, baseline_epochs=args.baseline_epochs,
            llm_sample_limit=args.llm_sample_limit, window_stride=args.window_stride,
            output_dir=args.output_dir, seed=args.seed)
    from ..evaluation.benchmark_runner import ensure_labeled_evaluation_windows, _fit_baselines, _evaluate, _write_report
    from ..models.baselines import matching_calibrators
    windows, cals = _recording_lovo_windows(sessions, held_out, args.window_stride)
    baselines = _fit_baselines(windows["train"], windows["val"], cals["train"], cals["val"],
        args.baseline_epochs, args.seed) if not args.no_baselines else {}
    test, calibrated = ensure_labeled_evaluation_windows(windows["test"], cals["test"], seed=args.seed + 2)
    seen = sorted(set(sessions) - {held_out})
    report = dict(evaluation="lovo", held_out_vehicle=held_out, seen_vehicles=seen, fit_vehicles=seen,
        validation_vehicles=seen, test_vehicles=[held_out], seed=args.seed,
        recording_counts={name: len(value["recordings"]) for name, value in sessions.items()},
        calibration_available=sessions[held_out]["calibrator"].mode == "calibrated",
        model_training_provenance="Caller must supply a checkpoint trained only on seen vehicles; runner never fits Qwen.", modes={})
    for mode, paired in (("calibrated_5s", calibrated), ("cold_start_0s", matching_calibrators(test))):
        report["modes"][mode] = dict(test_windows=len(test),
            models=_evaluate(model, test, paired, baselines, args.llm_sample_limit, args.seed))
    safe_vehicle = "".join(c if c.isalnum() or c in "-_" else "_" for c in held_out)
    _write_report(report, args.output_dir, f"lovo_{safe_vehicle}_report")
    return report


def _parser():
    parser = argparse.ArgumentParser(prog="can-llm-ids")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare-data")
    prepare.add_argument("--input", help="file, recording directory, vehicle-directory parent, or Vehicle=Path mappings separated by commas")
    prepare.add_argument("--format", choices=("hcrl", "csv", "generic", "asc", "socketcan"), default="csv")
    prepare.add_argument("--vehicle-id", default="vehicle")
    prepare.add_argument("--attack-type", type=lambda value: AttackType(value).value, choices=[kind.value for kind in list(AttackType)[1:]],
                         help="override HCRL attack label inference from recording filenames")
    prepare.add_argument("--synthetic-vehicles")
    prepare.add_argument("--duration-sec", type=float, default=12.)
    prepare.add_argument("--output-dir", required=True)
    prepare.add_argument("--seed", type=int, default=0)
    for name in ("train", "eval-single", "eval-lovo", "infer", "verify-export"):
        p = sub.add_parser(name)
        model_choice = p.add_mutually_exclusive_group()
        model_choice.add_argument("--compact-qwen", action="store_true")
        model_choice.add_argument("--base-model", default="Qwen/Qwen3.5-2B")
        p.add_argument("--load-in-4bit", action="store_true")
        p.add_argument("--device")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--checkpoint-dir", required=name in ("eval-single", "eval-lovo", "verify-export"))
        if name in ("train", "eval-single", "eval-lovo"):
            p.add_argument("--data-dir")
            p.add_argument("--synthetic-smoke", action="store_true")
            p.add_argument("--window-stride", type=int, default=32)
            p.add_argument("--max-windows", type=int)
        if name == "train":
            p.add_argument("--config")
            p.add_argument("--model-config", help="YAML bridge and LoRA hyperparameters for a new model")
            p.add_argument("--run-id")
            p.add_argument("--output-root")
            p.add_argument("--stages", default="1,2,3")
        elif name.startswith("eval-"):
            p.add_argument("--output-dir", required=True)
            p.add_argument("--baseline-epochs", type=int, default=8)
            p.add_argument("--llm-sample-limit", type=int, default=16 if name == "eval-single" else 12)
            p.add_argument("--no-baselines", action="store_true")
            if name == "eval-lovo":
                p.add_argument("--held-out-vehicle", default="all")
        elif name == "infer":
            p.add_argument("--input", help="CAN log path, or - to read from stdin")
            p.add_argument("--prompt", help="additional natural-language question about the CAN window")
            p.add_argument("--format", choices=("hcrl", "csv", "generic", "asc", "socketcan"), default="csv")
            p.add_argument("--synthetic-demo", action="store_true")
            p.add_argument("--attack", choices=("A1", "A2", "A3", "A4", "A5"))
            p.add_argument("--max-new-tokens", type=int, default=640)
            p.add_argument("--calibrator", help="saved vehicle calibrator.json")
            p.add_argument("--task-type", default="T1_detect_localize_json")
        else:
            p.add_argument("--max-shard-mb", type=float, default=40.)
    return parser


def main(argv=None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare-data":
            result = _prepare(args)
        else:
            if args.compact_qwen and args.load_in_4bit:
                raise ValueError("--load-in-4bit requires pretrained weights")
            if args.command == "verify-export":
                directory = Path(args.checkpoint_dir)
                if not directory.is_dir():
                    raise ValueError("checkpoint directory does not exist")
                files = [p for p in directory.rglob("*") if p.is_file()]
                if not files or any(p.stat().st_size > args.max_shard_mb * 1024 * 1024 for p in files):
                    raise ValueError("checkpoint file exceeds requested size limit")
                manifest = json.loads((directory / "export_manifest.json").read_text(encoding="utf-8"))
                if manifest.get("contains_frozen_base_weights") is not False:
                    raise ValueError("checkpoint contains frozen base weights")
                model = _model(args)
                loaded = load_git_portable_checkpoint(model, directory)
                result = dict(verified=True, files=len(files), **loaded)
            elif args.command == "infer":
                if args.synthetic_demo:
                    cal, traffic = split_normal_preamble(_synthetic("Sonata", seed=args.seed)["Sonata"])
                elif args.input:
                    cal, traffic = OnlineVehicleCalibrator.uncalibrated(), _read_frames(args.input, args.format)
                else:
                    raise ValueError("infer requires --input or --synthetic-demo")
                if not traffic:
                    raise ValueError("inference requires at least one valid frame")
                if args.prompt is not None and not args.prompt.strip():
                    raise ValueError("--prompt must not be empty")
                if args.input and len(traffic) > 64:
                    print("infer: only the first 64 frames are analyzed", file=sys.stderr)
                if args.calibrator:
                    cal = OnlineVehicleCalibrator.from_json(args.calibrator)
                window = next(extract_sliding_windows(traffic, include_partial=True))
                if args.attack:
                    window = CounterfactualTwinEngine(seed=args.seed).generate(window, args.attack, calibrator=cal)
                model = _model(args)
                prediction = model.predict_and_explain(window, cal, task_type=args.task_type,
                    force_explain=True, max_new_tokens=args.max_new_tokens, user_prompt=args.prompt)
                result = dict(alert=prediction.alert.model_dump(mode="json"), raw_llm_explanation=prediction.raw_text,
                              used_llm=prediction.used_llm, used_fallback=prediction.used_fallback)
            else:
                windows, cals, sessions = _load_data(args)
                model = _model(args)
                if args.command == "train":
                    config = TrainingConfig.from_yaml(args.config) if args.config else TrainingConfig()
                    if args.synthetic_smoke and not args.config:
                        for stage in (1, 2, 3):
                            setattr(config, f"stage{stage}", StageHyperparameters(stage, 1, max_steps=2, batch_size=2,
                                grad_accum_steps=1, samples_per_epoch=4))
                    config.run_id = args.run_id or config.run_id
                    config.output_root = args.output_root or config.output_root
                    trainer = ThreeStageTrainer(model, windows["train"], windows["val"], cals["train"], config, val_calibrator=cals["val"])
                    summary = trainer.run_full_curriculum(tuple(int(s) for s in args.stages.split(",")))
                    result = {k: summary[k] for k in ("run_id", "checkpoint_dir", "export", "calibration")}
                elif args.command == "eval-single":
                    result = run_single_dataset_benchmark(model, windows["train"], windows["val"], windows["test"], cals,
                        run_baselines=not args.no_baselines, baseline_epochs=args.baseline_epochs,
                        llm_sample_limit=args.llm_sample_limit, output_dir=args.output_dir, seed=args.seed)
                else:
                    held_out = sessions if args.held_out_vehicle == "all" else [args.held_out_vehicle]
                    result = {name: _run_lovo(model, sessions, name, args) for name in held_out}
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    except (ValueError, OSError, KeyError, StopIteration) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
