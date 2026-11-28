"""WP5 config contracts, leakage guards and real Windows checkpoint recovery."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

import pytest
import torch

from can_llm_ids.cli.main import _model_configs
from can_llm_ids.data.dataset import StratifiedCANBatchSampler, build_offline_tokenizer
from can_llm_ids.models import (
    CANBridgeConfig, CANQwenModel, LoRASetupConfig, build_compact_qwen35_config,
    load_qwen35_backbone, save_git_portable_checkpoint,
)
from can_llm_ids.schema import AlertOutput
from can_llm_ids.training import TrainingConfig


ROOT = Path(__file__).resolve().parents[1]
SHELL_SCRIPT = ROOT / "scripts/autodl_setup_and_train.sh"
POWERSHELL_SCRIPT = ROOT / "scripts/local_pull_and_verify.ps1"


def test_qwen35_architecture_and_hybrid_lora_targets():
    bridge, lora = _model_configs(ROOT / "configs/model_qwen35_2b.yaml")
    assert (bridge.num_layers, bridge.d_can, bridge.d_llm) == (4, 512, 2048)
    expected = {"q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
                "out_proj", "gate_proj", "up_proj", "down_proj"}
    assert len(lora.target_modules) == 10
    assert set(lora.target_modules) == expected


class SamplerMetadata:
    """Minimal dataset protocol: normal, hard benign and all five attack strata."""
    strata = [(0, False), (0, True), *((label, False) for label in range(1, 6))]
    effective_task_probabilities = {"T1_detect_localize_json": 1.0}
    plan = [(index, "T1_detect_localize_json") for index in range(7)]

    def __len__(self):
        return len(self.strata)


@pytest.mark.parametrize("filename,batch_size", [
    ("local_debug_8gb.yaml", 3), ("autodl_rtx4090_24gb.yaml", 8),
])
def test_training_configs_construct_balanced_batches(filename, batch_size):
    config = TrainingConfig.from_yaml(ROOT / "configs" / filename)
    assert config.max_shard_size_bytes < 40 * 1024 * 1024
    dataset = SamplerMetadata()
    for stage in (config.stage1, config.stage2, config.stage3):
        assert stage.batch_size == batch_size
        sampler = StratifiedCANBatchSampler(dataset, stage.batch_size, num_batches=3)
        for batch in sampler:
            assert len(batch) == batch_size
            benign = sum(dataset.strata[index][0] == 0 for index in batch)
            assert .3 <= benign / batch_size <= .4


@pytest.fixture(scope="module")
def usable_bash():
    candidates = [shutil.which("bash")]
    if os.name == "nt":
        candidates += [str(Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe")]
    for candidate in candidates:
        # Never launch the System32/Sysnative WSL proxy, even to probe it.
        if not candidate or any(part.lower() in {"system32", "sysnative", "windowsapps"}
                                for part in Path(candidate).parts):
            continue
        if not Path(candidate).is_file():
            continue
        try:
            result = subprocess.run([candidate, "-c", "printf wp5-bash-ready"],
                                    capture_output=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0 and result.stdout == b"wp5-bash-ready":
            return candidate
    return None


def test_line_endings_storage_and_shell_syntax(usable_bash):
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
    for rule in ("*.sh text eol=lf", "*.ps1 text eol=crlf", "*.py text eol=lf",
                 "*.yaml text eol=lf", "*.safetensors binary"):
        assert rule in attributes
    raw = SHELL_SCRIPT.read_bytes()
    assert b"\r" not in raw
    assert raw.startswith(b"#!/usr/bin/env bash\nset -euo pipefail\n")
    script = raw.decode("utf-8")
    for required in ("/root/autodl-tmp", "hf-mirror.com", "verify-export", "lovo_seen_",
                     "HF_HOME", "MODELSCOPE_CACHE", "TORCH_HOME", "PIP_CACHE_DIR", "TMPDIR",
                     'TEMP="$TMPDIR"', 'TMP="$TMPDIR"', "expandable_segments:True"):
        assert required in script
    # Structural checks remain active on machines without a usable native bash.
    assert script.count("<<'PY'\n") == len(re.findall(r"^PY$", script, re.M))
    for block in re.findall(r"<<'PY'\n(.*?)\nPY", script, re.S):
        compile(block, str(SHELL_SCRIPT), "exec")
    assert 'if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then\n    main "$@"\nfi' in script
    commands = script.replace("\\\n", " ")
    trains = re.findall(r"^\s*can-llm-ids train .*$", commands, re.M)
    assert len(trains) == 3
    assert all("LOVO_ALL_DIR" not in command for command in trains)
    assert any('--data-dir "$LOVO_SEEN_DIR"' in command and '"$RUN_ID_LOVO"' in command for command in trains)
    assert re.search(r'can-llm-ids eval-lovo .*--data-dir "\$LOVO_ALL_DIR"', commands)
    assert script.index("            assert_seen_only\n") < script.index('--data-dir "$LOVO_SEEN_DIR"')
    assert 'AUTO_GIT_PUSH=${AUTO_GIT_PUSH:-0}' in script
    assert script.index("path.stat().st_size > 45 * 1024 * 1024") < script.index("    git add --")
    if usable_bash:
        result = subprocess.run([usable_bash, "-n", SHELL_SCRIPT.as_posix()], capture_output=True, timeout=15)
        assert result.returncode == 0, result.stderr.decode(errors="replace")


@pytest.mark.parametrize("held_out", ["Sonata", "Soul", "Spark"])
@pytest.mark.parametrize("synthetic", [False, True])
def test_lovo_preparation_excludes_held_out(usable_bash, tmp_path, held_out, synthetic):
    if not usable_bash:
        pytest.skip("No usable native bash; Python structural and manifest checks still run")
    survival = tmp_path / "Survival with spaces"
    for vehicle in ("Sonata", "Soul", "Spark"):
        (survival / vehicle).mkdir(parents=True)
    # Execute the actual preparation function; intercept only the external CLI.
    harness = f"""
source {shlex.quote(SHELL_SCRIPT.as_posix())}
HELD_OUT_VEHICLE={held_out}
HCRL_SURVIVAL_DIR={shlex.quote('' if synthetic else survival.as_posix())}
ALLOW_SYNTHETIC_FALLBACK={int(synthetic)}
LOVO_SEEN_DIR=lovo_seen_{held_out}
LOVO_ALL_DIR=lovo_all
can-llm-ids() {{ printf '%s\\037' "$@"; printf '\\n'; }}
prepare_lovo
"""
    result = subprocess.run([usable_bash, "-c", harness], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    commands = [line.rstrip("\x1f").split("\x1f") for line in result.stdout.splitlines()]
    assert len(commands) == 2
    expected_seen = {"Sonata", "Soul", "Spark"} - {held_out}
    for command, expected, directory in zip(commands, [expected_seen, {"Sonata", "Soul", "Spark"}],
                                             [f"lovo_seen_{held_out}", "lovo_all"]):
        assert command[0] == "prepare-data"
        assert command[command.index("--output-dir") + 1] == directory
        option = "--synthetic-vehicles" if synthetic else "--input"
        items = command[command.index(option) + 1].split(",")
        assert {item.split("=", 1)[0] for item in items} == expected
        if not synthetic:
            assert all(Path(item.split("=", 1)[1]).is_dir() for item in items)


def test_manifest_guard_rejects_training_leakage(tmp_path, monkeypatch, capsys):
    script = SHELL_SCRIPT.read_text(encoding="utf-8")
    guard = re.search(r"assert_seen_only\(\).*?<<'PY'\n(.*?)\nPY", script, re.S).group(1)
    seen, all_dir = tmp_path / "seen", tmp_path / "all"
    for path in (seen, all_dir):
        path.mkdir()
    (all_dir / "manifest.json").write_text(json.dumps({"vehicles": dict.fromkeys(["Sonata", "Soul", "Spark"])}))
    monkeypatch.setattr("sys.argv", ["guard", str(seen), str(all_dir), "Spark"])
    (seen / "manifest.json").write_text(json.dumps({"vehicles": dict.fromkeys(["Sonata", "Soul"])}))
    exec(compile(guard, str(SHELL_SCRIPT), "exec"), {})
    assert "held out: Spark" in capsys.readouterr().out
    (seen / "manifest.json").write_text((all_dir / "manifest.json").read_text())
    with pytest.raises(SystemExit, match="LOVO leakage guard failed"):
        exec(compile(guard, str(SHELL_SCRIPT), "exec"), {})


@pytest.fixture(scope="module")
def windows_recovery_repo(tmp_path_factory):
    powershell = shutil.which("powershell.exe")
    if not powershell:
        pytest.skip("Windows PowerShell required for real Windows CLI integration")
    root = tmp_path_factory.mktemp("wp5 recovery repo")
    (root / "scripts").mkdir()
    shutil.copy2(POWERSHELL_SCRIPT, root / "scripts" / POWERSHELL_SCRIPT.name)
    scripts_dir = root / ".venv/Scripts"
    scripts_dir.mkdir(parents=True)
    # Copy the real distlib launcher, which retains the installed venv interpreter.
    # No mocked model, CLI or inference output is used in this integration test.
    shutil.copy2(ROOT / ".venv/Scripts/can-llm-ids.exe", scripts_dir)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        torch.manual_seed(17)
        compact = build_compact_qwen35_config(hidden_size=32)
        model = CANQwenModel(load_qwen35_backbone(config=compact), build_offline_tokenizer(),
                             CANBridgeConfig(d_can=32, d_llm=32, num_heads=4,
                                             ffn_intermediate_size=64, dropout=0.),
                             lora_config=LoRASetupConfig(r=4, lora_alpha=8, lora_dropout=0.))
        checkpoint = root / "artifacts/exported_adapters/wp5_compact"
        save_git_portable_checkpoint(model, checkpoint, max_shard_size_bytes=40 * 1024 * 1024 - 1,
                                    extra_metadata={"compact_base_seed": 17,
                                                    "compact_qwen_config": compact.to_dict()})
    finally:
        torch.set_num_threads(previous_threads)
    reports = root / "artifacts/reports/wp5_compact"
    reports.mkdir(parents=True)
    (reports / "single_dataset_report.json").write_text('{"integration_report": true}', encoding="utf-8")
    (reports / "single_dataset_report.md").write_text("Compact recovery benchmark summary", encoding="utf-8")
    return powershell, root


def _run_recovery(fixture, *options):
    powershell, root = fixture
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": "",
           "TOKENIZERS_PARALLELISM": "false", "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                           str(root / "scripts/local_pull_and_verify.ps1"), "-SkipGitPull",
                           "-CompactQwen", *options], cwd=ROOT, env=env,
                          capture_output=True, encoding="utf-8", errors="replace", timeout=180)


def _json_objects(output):
    """Read full CLI JSON objects between PowerShell's human-readable headings."""
    decoder, objects, offset = json.JSONDecoder(), [], 0
    while offset < len(output):
        start = output.find("{", offset)
        if start < 0:
            break
        try:
            value, end = decoder.raw_decode(output[start:])
        except ValueError:
            offset = start + 1
        else:
            objects.append(value)
            offset = start + end
    return objects


def test_windows_pull_verify_and_real_dual_path_inference(windows_recovery_repo):
    result = _run_recovery(windows_recovery_repo, "-RunId", "wp5_compact")
    assert result.returncode == 0, result.stdout + result.stderr
    objects = _json_objects(result.stdout)
    verification = next(item for item in objects if item.get("verified"))
    assert verification["contains_frozen_base_weights"] is False
    assert verification["missing_keys"] == verification["unexpected_keys"] == []
    predictions = [item for item in objects if "alert" in item]
    assert len(predictions) == 2
    for prediction in predictions:
        AlertOutput.model_validate(prediction["alert"])
        assert isinstance(prediction["raw_llm_explanation"], str)
        assert prediction["used_llm"] is True
        assert isinstance(prediction["used_fallback"], bool)
    for marker in ("normal synthetic window", "A5 stealth masquerade", "integration_report",
                   "Compact recovery benchmark summary", "Local verification completed"):
        assert marker in result.stdout
    for directory in ("tmp", "huggingface", "torch", "modelscope", "pip"):
        assert (windows_recovery_repo[1] / ".cache" / directory).is_dir()


def test_windows_auto_resolve_and_input_log(windows_recovery_repo):
    from can_llm_ids.data.parsers import generate_realistic_vehicle_session

    root = windows_recovery_repo[1]
    frames = generate_realistic_vehicle_session("Sonata", 12., seed=42)[:64]
    # SocketCAN format is a real alternative to the built-in demonstration.
    log = root / "input with spaces.log"
    log.write_text("\n".join(f"({frame.timestamp:.6f}) can0 {frame.arbitration_id:03X}#{frame.data.hex()}"
                              for frame in frames), encoding="utf-8")
    result = _run_recovery(windows_recovery_repo, "-InputLog", str(log), "-Format", "socketcan")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Verifying run: wp5_compact" in result.stdout
    predictions = [item for item in _json_objects(result.stdout) if "alert" in item]
    assert len(predictions) == 1
    AlertOutput.model_validate(predictions[0]["alert"])


@pytest.mark.parametrize("arguments,message", [
    (["-RunId", "missing_run"], "Exported checkpoint does not exist"),
    (["-RunId", "wp5_compact", "-MaxShardMB", "0.0001"], "verify-export failed"),
    (["-RunId", ".."], "RunId must be a single directory name"),
])
def test_windows_errors_do_not_report_success(windows_recovery_repo, arguments, message):
    result = _run_recovery(windows_recovery_repo, *arguments)
    assert result.returncode != 0
    assert message in result.stdout + result.stderr
    assert "Local verification completed" not in result.stdout
