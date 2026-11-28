"""Portable delta checkpoints: never serialize the frozen Qwen backbone.

The destination must be empty. File limits include safetensors headers and
JSON metadata, not just tensor payload bytes. Load the identical base model
and tokenizer first; this format deliberately cannot reconstruct base weights.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save

from .qwen_multimodal import LoRASetupConfig


def _adapter_state(model):
    if not hasattr(model.qwen, "peft_config"):
        return {}
    from peft import get_peft_model_state_dict
    if set(model.qwen.peft_config) != {"default"}:
        raise ValueError("portable export supports one default LoRA adapter")
    state = get_peft_model_state_dict(model.qwen, save_embedding_layers=False)
    if any("lora_" not in name for name in state):
        raise ValueError("only LoRA adapter tensors may be exported, not base weights or modules_to_save")
    return state


def _special_rows(model):
    ids = list(model.special_token_ids.values())
    embedding = model.qwen.get_input_embeddings().weight
    head = model.qwen.get_output_embeddings().weight
    state = {"special_tokens.input_embeddings": embedding[ids]}
    if head.data_ptr() != embedding.data_ptr():
        state["special_tokens.lm_head"] = head[ids]
    return state


def _json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def save_git_portable_checkpoint(model, output_dir, *, max_shard_size_bytes=40 * 1024 * 1024,
                                 save_dtype=torch.bfloat16, extra_metadata=None) -> dict:
    """Export bridge, adapter and four special-token rows to bounded shards."""
    if max_shard_size_bytes < 1:
        raise ValueError("max_shard_size_bytes must be positive")
    destination = Path(output_dir)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("checkpoint output_dir must be empty; use a new run directory")
    if save_dtype is not None and not save_dtype.is_floating_point:
        raise ValueError("save_dtype must be floating point or None")
    state = {f"can_bridge.{k}": v for k, v in model.can_bridge.state_dict().items()}
    state.update({f"lora_adapter.{k}": v for k, v in _adapter_state(model).items()})
    state.update(_special_rows(model))
    # Explicit allowlist: a future change cannot accidentally add base matrices.
    assert all(k.startswith("can_bridge.") or (k.startswith("lora_adapter.") and "lora_" in k)
               or k in ("special_tokens.input_embeddings", "special_tokens.lm_head") for k in state)
    tensors = {}
    for name, value in state.items():
        tensor = value.detach().to(device="cpu", dtype=save_dtype if value.is_floating_point() and save_dtype else value.dtype)
        tensors[name] = tensor.contiguous().clone()
    groups, current, estimate = [], {}, 8
    for name, tensor in sorted(tensors.items()):
        payload = tensor.numel() * tensor.element_size()
        # Generous upper bound for dtype, dimensions and data-offset JSON.
        bound = payload + len(name.encode("utf-8")) + 256 + 64 * tensor.ndim
        if bound + 8 > max_shard_size_bytes:
            serialized = save({name: tensor})
            if len(serialized) > max_shard_size_bytes:
                raise ValueError(f"single indivisible tensor exceeds shard limit: {name} ({len(serialized)} bytes)")
            if current:
                groups.append(current)
                current, estimate = {}, 8
            groups.append({name: tensor})
        else:
            if current and estimate + bound > max_shard_size_bytes:
                groups.append(current)
                current, estimate = {}, 8
            current[name] = tensor
            estimate += bound
    if current:
        groups.append(current)
    names = [f"model-{i:05d}-of-{len(groups):05d}.safetensors" for i in range(1, len(groups) + 1)]
    weight_map = {key: filename for filename, group in zip(names, groups) for key in group}
    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    manifest = dict(format_version=1, format="can-qwen-delta", base_model=getattr(model.qwen.config, "_name_or_path", ""),
                    save_dtype=str(save_dtype), max_shard_size_bytes=max_shard_size_bytes,
                    tensor_count=len(tensors), total_tensor_bytes=total_size, shards=names,
                    contains_frozen_base_weights=False, extra_metadata=extra_metadata or {})
    documents = {
        "bridge_config.json": asdict(model.can_bridge.config),
        "lora_config.json": asdict(model.lora_setup_config) if model.lora_setup_config else None,
        "calibration_thresholds.json": model.calibration_thresholds,
        "tokenizer_special_tokens.json": model.special_token_ids,
        "model.safetensors.index.json": {"metadata": {"total_size": total_size}, "weight_map": weight_map},
        "export_manifest.json": manifest,
    }
    encoded = {name: _json_bytes(value) for name, value in documents.items()}
    for name, data in encoded.items():
        if len(data) > max_shard_size_bytes:
            raise OSError(f"metadata file exceeds file limit: {name}; reduce extra_metadata or increase limit")
    destination.mkdir(parents=True, exist_ok=True)
    written = []
    try:
        for name, group in zip(names, groups):
            data = save(group)
            if len(data) > max_shard_size_bytes:
                raise OSError(f"serialized shard unexpectedly exceeds limit: {name}")
            path = destination / name
            written.append(path)
            path.write_bytes(data)
        for name, data in encoded.items():
            path = destination / name
            written.append(path)
            path.write_bytes(data)
        assert all(path.stat().st_size <= max_shard_size_bytes for path in destination.iterdir())
    except Exception:
        # Only files created by this call, never recursive directory deletion.
        for path in written:
            path.unlink(missing_ok=True)
        raise
    return manifest


def load_git_portable_checkpoint(model, checkpoint_dir, *, strict=True) -> dict:
    """Restore a delta onto an independently loaded, identical Qwen backbone."""
    directory = Path(checkpoint_dir)
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))
    manifest = read("export_manifest.json")
    if manifest.get("format_version") != 1 or manifest.get("contains_frozen_base_weights") is not False:
        raise ValueError("unsupported or non-delta checkpoint")
    if read("tokenizer_special_tokens.json") != model.special_token_ids:
        raise ValueError("special CAN token IDs differ; load the matching tokenizer")
    if strict and read("bridge_config.json") != asdict(model.can_bridge.config):
        raise ValueError("bridge configuration differs from checkpoint")
    index = read("model.safetensors.index.json")
    weight_map = index["weight_map"]
    state = {}
    for filename in sorted(set(weight_map.values())):
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError("invalid checkpoint shard filename")
        shard = load_file(str(directory / filename), device="cpu")
        if set(shard) != {k for k, v in weight_map.items() if v == filename}:
            raise ValueError("shard contents disagree with index")
        state.update(shard)
    if any(not (k.startswith("can_bridge.") or (k.startswith("lora_adapter.") and "lora_" in k)
                or k in ("special_tokens.input_embeddings", "special_tokens.lm_head")) for k in state):
        raise ValueError("checkpoint contains forbidden base weights")
    lora = read("lora_config.json")
    if lora is not None:
        lora["target_modules"] = tuple(lora["target_modules"])
        config = LoRASetupConfig(**lora)
        if not hasattr(model.qwen, "peft_config"):
            model.apply_lora(config)
        elif strict and (model.lora_setup_config is None or asdict(model.lora_setup_config) != asdict(config)):
            raise ValueError("LoRA configuration differs from checkpoint")
    elif strict and hasattr(model.qwen, "peft_config"):
        raise ValueError("checkpoint has no LoRA adapter")
    expected = {f"can_bridge.{k}": v for k, v in model.can_bridge.state_dict().items()}
    expected.update({f"lora_adapter.{k}": v for k, v in _adapter_state(model).items()})
    expected.update(_special_rows(model))
    missing, unexpected = sorted(expected.keys() - state.keys()), sorted(state.keys() - expected.keys())
    if strict and (missing or unexpected):
        raise ValueError(f"delta state mismatch: missing={missing}, unexpected={unexpected}")
    for key in state.keys() & expected.keys():
        if state[key].shape != expected[key].shape:
            raise ValueError(f"tensor shape mismatch: {key}")
    bridge = {k.removeprefix("can_bridge."): v for k, v in state.items() if k.startswith("can_bridge.")}
    model.can_bridge.load_state_dict(bridge, strict=strict)
    adapter = {k.removeprefix("lora_adapter."): v for k, v in state.items() if k.startswith("lora_adapter.")}
    if adapter:
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(model.qwen, adapter, adapter_name="default")
    ids = list(model.special_token_ids.values())
    with torch.no_grad():
        for key, module in (("special_tokens.input_embeddings", model.qwen.get_input_embeddings()),
                            ("special_tokens.lm_head", model.qwen.get_output_embeddings())):
            if key in state:
                module.weight[ids] = state[key].to(module.weight)
    model.calibration_thresholds = read("calibration_thresholds.json")
    return {**manifest, "missing_keys": missing, "unexpected_keys": unexpected}
