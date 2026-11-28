#!/usr/bin/env bash
set -euo pipefail

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

setup_storage() {
    AUTODL_TMP_ROOT=${AUTODL_TMP_ROOT:-/root/autodl-tmp}
    if [[ "$AUTODL_TMP_ROOT" == /root/autodl-tmp && ! -d "$AUTODL_TMP_ROOT" ]]; then
        AUTODL_TMP_ROOT="$REPO_ROOT/.cache"
        printf 'WARNING: /root/autodl-tmp is absent; using %s (check free space).\n' "$AUTODL_TMP_ROOT" >&2
    fi
    mkdir -p "$AUTODL_TMP_ROOT"
    AUTODL_TMP_ROOT=$(cd "$AUTODL_TMP_ROOT" && pwd)
    export AUTODL_TMP_ROOT
    export HF_HOME="$AUTODL_TMP_ROOT/huggingface"
    export MODELSCOPE_CACHE="$AUTODL_TMP_ROOT/modelscope"
    export TORCH_HOME="$AUTODL_TMP_ROOT/torch"
    export PIP_CACHE_DIR="$AUTODL_TMP_ROOT/pip"
    export TMPDIR="$AUTODL_TMP_ROOT/tmp"
    export TEMP="$TMPDIR" TMP="$TMPDIR"
    export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    mkdir -p "$HF_HOME" "$MODELSCOPE_CACHE" "$TORCH_HOME" "$PIP_CACHE_DIR" "$TMPDIR"
    printf 'Caches, build files and venv use %s\n' "$AUTODL_TMP_ROOT"
    df -h "$AUTODL_TMP_ROOT"
}

setup_environment() {
    local venv_dir="$AUTODL_TMP_ROOT/venv_can_ids"
    if [[ ! -x "$venv_dir/bin/python" ]]; then
        "${PYTHON_BIN:-python3}" -c 'import sys; assert sys.version_info >= (3, 12), "Python >=3.12 required (set PYTHON_BIN)"'
        "${PYTHON_BIN:-python3}" -m venv "$venv_dir"
    fi
    # shellcheck disable=SC1091
    source "$venv_dir/bin/activate"
    python -m pip install -e .
    if ! python -c 'import modelscope' >/dev/null 2>&1; then
        python -m pip install modelscope
    fi
    if [[ "${INSTALL_FAST_KERNELS:-0}" == 1 ]]; then
        local package
        for package in causal-conv1d flash-linear-attention; do
            if ! python -m pip install "$package"; then
                printf 'WARNING: optional %s build/wheel unavailable; continuing with PyTorch kernels.\n' "$package" >&2
            fi
        done
    fi
}

prepare_single() {
    if [[ -n "$HCRL_SINGLE_INPUT" ]]; then
        [[ -e "$HCRL_SINGLE_INPUT" ]] || fail "HCRL_SINGLE_INPUT does not exist: $HCRL_SINGLE_INPUT"
        can-llm-ids prepare-data --input "$HCRL_SINGLE_INPUT" --format hcrl \
            --vehicle-id CarHacking --output-dir "$WORK_DATA_DIR/single"
    elif [[ "$ALLOW_SYNTHETIC_FALLBACK" == 1 ]]; then
        printf 'WARNING: single run uses synthetic data, not an HCRL benchmark.\n' >&2
        can-llm-ids prepare-data --synthetic-vehicles Sonata --output-dir "$WORK_DATA_DIR/single"
    else
        fail 'Set HCRL_SINGLE_INPUT, or explicitly set ALLOW_SYNTHETIC_FALLBACK=1 for development.'
    fi
}

prepare_lovo() {
    local vehicle seen_names="" seen_mapping="" all_mapping=""
    case "$HELD_OUT_VEHICLE" in Sonata|Soul|Spark) ;; *) fail 'HELD_OUT_VEHICLE must be Sonata, Soul or Spark.' ;; esac
    for vehicle in Sonata Soul Spark; do
        if [[ -n "$HCRL_SURVIVAL_DIR" ]]; then
            [[ -d "$HCRL_SURVIVAL_DIR/$vehicle" ]] || fail "Missing Survival vehicle directory: $HCRL_SURVIVAL_DIR/$vehicle"
            all_mapping+="${all_mapping:+,}$vehicle=$HCRL_SURVIVAL_DIR/$vehicle"
        fi
        if [[ "$vehicle" != "$HELD_OUT_VEHICLE" ]]; then
            seen_names+="${seen_names:+,}$vehicle"
            seen_mapping+="${seen_mapping:+,}$vehicle=$HCRL_SURVIVAL_DIR/$vehicle"
        fi
    done
    if [[ -n "$HCRL_SURVIVAL_DIR" ]]; then
        [[ "$HCRL_SURVIVAL_DIR" != *,* ]] || fail 'Vehicle mapping paths cannot contain commas.'
        can-llm-ids prepare-data --input "$seen_mapping" --format hcrl --output-dir "$LOVO_SEEN_DIR"
        can-llm-ids prepare-data --input "$all_mapping" --format hcrl --output-dir "$LOVO_ALL_DIR"
    elif [[ "$ALLOW_SYNTHETIC_FALLBACK" == 1 ]]; then
        printf 'WARNING: LOVO run uses synthetic vehicles, not an HCRL benchmark.\n' >&2
        can-llm-ids prepare-data --synthetic-vehicles "$seen_names" --output-dir "$LOVO_SEEN_DIR"
        can-llm-ids prepare-data --synthetic-vehicles Sonata,Soul,Spark --output-dir "$LOVO_ALL_DIR"
    else
        fail 'Set HCRL_SURVIVAL_DIR, or explicitly set ALLOW_SYNTHETIC_FALLBACK=1 for development.'
    fi
}

assert_seen_only() {
    python - "$LOVO_SEEN_DIR" "$LOVO_ALL_DIR" "$HELD_OUT_VEHICLE" <<'PY'
import json
from pathlib import Path
import sys
seen_dir, all_dir, held_out = sys.argv[1:]
seen = set(json.loads((Path(seen_dir) / "manifest.json").read_text())["vehicles"])
all_vehicles = set(json.loads((Path(all_dir) / "manifest.json").read_text())["vehicles"])
expected = {"Sonata", "Soul", "Spark"}
if seen != expected - {held_out} or all_vehicles != expected:
    raise SystemExit(f"LOVO leakage guard failed: seen={seen}, all={all_vehicles}, held_out={held_out}")
print(f"LOVO training vehicles: {sorted(seen)}; held out: {held_out}")
PY
}

verify_and_explain() {
    local run_id="$1" checkpoint="artifacts/exported_adapters/$1" reports="artifacts/reports/$1"
    mkdir -p "$reports"
    can-llm-ids verify-export "${MODEL_ARGS[@]}" --checkpoint-dir "$checkpoint" --max-shard-mb 40
    can-llm-ids infer "${MODEL_ARGS[@]}" --checkpoint-dir "$checkpoint" --synthetic-demo \
        > "$reports/sample_infer.json"
    can-llm-ids infer "${MODEL_ARGS[@]}" --checkpoint-dir "$checkpoint" --synthetic-demo --attack A5 \
        > "$reports/sample_infer_A5.json"
    # Record provenance explicitly: demonstration outputs are not benchmark scores.
    python - "$reports/workflow.json" "$WORKFLOW_MODE" "$run_id" "$HELD_OUT_VEHICLE" \
        "$HCRL_SINGLE_INPUT" "$HCRL_SURVIVAL_DIR" <<'PY'
import json
from pathlib import Path
import sys
path, mode, run_id, held_out, single, survival = sys.argv[1:]
Path(path).write_text(json.dumps(dict(workflow_mode=mode, run_id=run_id,
    held_out_vehicle=held_out if "_lovo_" in run_id else None,
    hcrl_single_input=single, hcrl_survival_dir=survival,
    inference_samples="synthetic normal and A5 demonstrations"), indent=2), encoding="utf-8")
PY
    COMPLETED_RUNS+=("$run_id")
}

git_return() {
    local run_id remote="${GIT_REMOTE:-origin}" branch="${GIT_BRANCH:-main}"
    local paths=()
    for run_id in "${COMPLETED_RUNS[@]}"; do
        paths+=("artifacts/exported_adapters/$run_id" "artifacts/reports/$run_id")
    done
    # Check every file, including JSON/Markdown, before any git add.
    python - "${paths[@]}" <<'PY'
from pathlib import Path
import sys
for directory in sys.argv[1:]:
    root = Path(directory)
    if root.is_symlink() or not root.is_dir() or not any(root.iterdir()):
        raise SystemExit(f"Missing/empty/linked return directory: {root}")
    for path in root.rglob("*"):
        if path.is_symlink():
            raise SystemExit(f"Refusing linked return artifact: {path}")
        if path.is_file() and path.stat().st_size > 45 * 1024 * 1024:
            raise SystemExit(f"Return artifact exceeds 45 MiB: {path}")
print("All return artifacts are <=45 MiB.")
PY
    if [[ "$AUTO_GIT_PUSH" != 1 ]]; then
        printf 'Git return disabled (AUTO_GIT_PUSH=0). Verified runs: %s\n' "${COMPLETED_RUNS[*]}"
        return
    fi
    git remote get-url "$remote"
    [[ "$(git branch --show-current)" == "$branch" ]] || fail "Checkout $branch before using AUTO_GIT_PUSH=1."
    git diff --cached --quiet || fail 'Index already contains staged changes; return artifacts separately.'
    git add -- "${paths[@]}"
    if ! git diff --cached --quiet; then
        git commit -m "Return verified CAN-Qwen3.5 adapters and reports: ${COMPLETED_RUNS[*]}"
    fi
    git push "$remote" "$branch"
}

main() {
    REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
    cd "$REPO_ROOT"
    WORKFLOW_MODE=${WORKFLOW_MODE:-both}
    BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3.5-2B}
    MODEL_CONFIG=${MODEL_CONFIG:-configs/model_qwen35_2b.yaml}
    TRAIN_CONFIG=${TRAIN_CONFIG:-configs/autodl_rtx4090_24gb.yaml}
    HCRL_SINGLE_INPUT=${HCRL_SINGLE_INPUT:-}
    HCRL_SURVIVAL_DIR=${HCRL_SURVIVAL_DIR:-}
    HELD_OUT_VEHICLE=${HELD_OUT_VEHICLE:-Spark}
    RUN_ID_PREFIX=${RUN_ID_PREFIX:-autodl_rtx4090}
    ALLOW_SYNTHETIC_FALLBACK=${ALLOW_SYNTHETIC_FALLBACK:-0}
    AUTO_GIT_PUSH=${AUTO_GIT_PUSH:-0}
    case "$WORKFLOW_MODE" in single|lovo|both|smoke) ;; *) fail 'WORKFLOW_MODE must be single, lovo, both or smoke.' ;; esac
    [[ "$RUN_ID_PREFIX" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || fail 'RUN_ID_PREFIX must be a safe directory name.'
    local run_stamp
    run_stamp="$(date -u +%Y%m%dT%H%M%SZ)_$$"
    RUN_ID_SINGLE="${RUN_ID_PREFIX}_single_${run_stamp}"
    RUN_ID_LOVO="${RUN_ID_PREFIX}_lovo_${HELD_OUT_VEHICLE}_${run_stamp}"
    COMPLETED_RUNS=()
    MODEL_ARGS=(--base-model "$BASE_MODEL")
    setup_storage
    WORK_DATA_DIR=${WORK_DATA_DIR:-$AUTODL_TMP_ROOT/can_ids_data/${RUN_ID_PREFIX}_${run_stamp}}
    LOVO_SEEN_DIR="$WORK_DATA_DIR/lovo_seen_${HELD_OUT_VEHICLE}"
    LOVO_ALL_DIR="$WORK_DATA_DIR/lovo_all"
    # Fresh directories prevent stale held-out files from surviving a rerun.
    [[ ! -e "$WORK_DATA_DIR" ]] || fail "WORK_DATA_DIR already exists; choose a fresh directory: $WORK_DATA_DIR"
    mkdir -p "$WORK_DATA_DIR"
    setup_environment
    if [[ "$WORKFLOW_MODE" == smoke ]]; then
        MODEL_ARGS=(--compact-qwen)
        local smoke_id="${RUN_ID_PREFIX}_smoke_${run_stamp}"
        can-llm-ids train "${MODEL_ARGS[@]}" --synthetic-smoke --run-id "$smoke_id" --output-root artifacts
        can-llm-ids eval-single "${MODEL_ARGS[@]}" --synthetic-smoke --no-baselines --llm-sample-limit 0 \
            --checkpoint-dir "artifacts/exported_adapters/$smoke_id" --output-dir "artifacts/reports/$smoke_id"
        verify_and_explain "$smoke_id"
    else
        [[ -f "$MODEL_CONFIG" && -f "$TRAIN_CONFIG" ]] || fail 'MODEL_CONFIG or TRAIN_CONFIG is missing.'
        if [[ "$WORKFLOW_MODE" == single || "$WORKFLOW_MODE" == both ]]; then
            prepare_single
            can-llm-ids train "${MODEL_ARGS[@]}" --model-config "$MODEL_CONFIG" --config "$TRAIN_CONFIG" \
                --data-dir "$WORK_DATA_DIR/single" --run-id "$RUN_ID_SINGLE" --output-root artifacts
            can-llm-ids eval-single "${MODEL_ARGS[@]}" --data-dir "$WORK_DATA_DIR/single" \
                --checkpoint-dir "artifacts/exported_adapters/$RUN_ID_SINGLE" --output-dir "artifacts/reports/$RUN_ID_SINGLE"
            verify_and_explain "$RUN_ID_SINGLE"
        fi
        if [[ "$WORKFLOW_MODE" == lovo || "$WORKFLOW_MODE" == both ]]; then
            prepare_lovo
            assert_seen_only
            can-llm-ids train "${MODEL_ARGS[@]}" --model-config "$MODEL_CONFIG" --config "$TRAIN_CONFIG" \
                --data-dir "$LOVO_SEEN_DIR" --run-id "$RUN_ID_LOVO" --output-root artifacts
            # All vehicles are loaded ONLY for evaluation, after training has finished.
            can-llm-ids eval-lovo "${MODEL_ARGS[@]}" --data-dir "$LOVO_ALL_DIR" \
                --checkpoint-dir "artifacts/exported_adapters/${RUN_ID_LOVO}" --held-out-vehicle "${HELD_OUT_VEHICLE}" \
                --output-dir "artifacts/reports/$RUN_ID_LOVO"
            verify_and_explain "$RUN_ID_LOVO"
        fi
    fi
    git_return
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
