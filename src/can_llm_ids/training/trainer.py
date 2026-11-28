"""Three-stage optimization, validation grounding audit and portable export."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from .losses import LossWeightsConfig, compute_joint_can_llm_loss, weighted_causal_lm_loss
from ..data.dataset import CANMultimodalDataset, CANMultimodalCollator, StratifiedCANBatchSampler
from ..features.calibrator import OnlineVehicleCalibrator
from ..models.qwen_multimodal import LoRASetupConfig
from ..models.checkpoint_io import save_git_portable_checkpoint


@dataclass
class StageHyperparameters:
    stage: int
    epochs: int
    max_steps: int | None = None
    batch_size: int = 4
    grad_accum_steps: int = 4
    bridge_lr: float = 3e-4
    lora_lr: float = 1.5e-4
    weight_decay: float = .01
    warmup_ratio: float = .08
    max_grad_norm: float = 1.
    permutation_probability: float = .65
    clock_probability: float = .50
    samples_per_epoch: int | None = None
    construct_twins: bool = True

    def __post_init__(self):
        if self.stage not in (1, 2, 3) or min(self.epochs, self.batch_size, self.grad_accum_steps) < 1:
            raise ValueError("invalid stage, epochs or batch size")
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError("max_steps counts positive optimizer steps")
        if not 0 <= self.warmup_ratio <= 1 or min(self.bridge_lr, self.lora_lr, self.max_grad_norm) <= 0:
            raise ValueError("invalid learning rate, clipping norm or warmup")


@dataclass
class TrainingConfig:
    run_id: str = "local_smoke"
    output_root: str = "artifacts"
    seed: int = 42
    mixed_precision: str = "bf16"
    gradient_checkpointing: bool = False
    max_shard_size_bytes: int = 40 * 1024 * 1024
    target_max_fpr: float = .005
    loss_weights: LossWeightsConfig = field(default_factory=LossWeightsConfig)
    stage1: StageHyperparameters = field(default_factory=lambda: StageHyperparameters(1, 1))
    stage2: StageHyperparameters = field(default_factory=lambda: StageHyperparameters(2, 3))
    stage3: StageHyperparameters = field(default_factory=lambda: StageHyperparameters(3, 1, bridge_lr=1e-4, lora_lr=5e-5))

    def __post_init__(self):
        if Path(self.run_id).name != self.run_id or self.run_id in ("", ".", ".."):
            raise ValueError("run_id must be a single directory name")
        if self.mixed_precision not in ("bf16", "fp32", "none"):
            raise ValueError("mixed_precision must be bf16, fp32 or none")
        if self.max_shard_size_bytes < 1 or not 0 <= self.target_max_fpr <= 1:
            raise ValueError("invalid shard limit or target FPR")

    @classmethod
    def from_yaml(cls, path):
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError("training YAML must be a mapping")
        data = dict(data)
        if "loss_weights" in data:
            data["loss_weights"] = LossWeightsConfig(**data["loss_weights"])
        defaults = cls()
        for stage in (1, 2, 3):
            key = f"stage{stage}"
            if key in data:
                values = {**asdict(getattr(defaults, key)), **data[key]}
                if values["stage"] != stage:
                    raise ValueError(f"{key} has mismatching stage number")
                data[key] = StageHyperparameters(**values)
        return cls(**data)

    def to_dict(self):
        result = asdict(self)
        result["output_root"] = str(self.output_root)
        return result


class ThreeStageTrainer:
    def __init__(self, model, train_windows, val_windows, calibrator=None, config=None, layouts=None, *, val_calibrator=None):
        self.model, self.config = model, config or TrainingConfig()
        self.train_windows, self.val_windows = list(train_windows), list(val_windows)
        if not self.train_windows or not self.val_windows:
            raise ValueError("nonempty train and validation windows are required")
        self.calibrator = calibrator
        self.val_calibrator = val_calibrator if val_calibrator is not None else (calibrator if isinstance(calibrator, OnlineVehicleCalibrator) else None)
        self.layouts, self.history = layouts, []
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)

    @property
    def device(self):
        return next(self.model.can_bridge.parameters()).device

    def _autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
            enabled=self.device.type == "cuda" and self.config.mixed_precision == "bf16")

    def _dataset(self, windows, calibrator, stage_cfg, *, validation=False):
        return CANMultimodalDataset(windows, self.model.tokenizer, calibrator, stage=stage_cfg.stage,
            window_size=self.model.can_bridge.config.window_size, seed=self.config.seed + (1000 if validation else 0),
            construct_twins=stage_cfg.construct_twins, layouts=self.layouts,
            permutation_probability=0. if validation else stage_cfg.permutation_probability,
            clock_probability=0. if validation else stage_cfg.clock_probability,
            samples_per_epoch=None if validation else stage_cfg.samples_per_epoch)

    def _validate(self, stage_cfg):
        dataset = self._dataset(self.val_windows, self.val_calibrator, stage_cfg, validation=True)
        loader = DataLoader(dataset, batch_size=stage_cfg.batch_size, collate_fn=CANMultimodalCollator(self.model.tokenizer))
        total = intact = zero = count = 0
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad(), self._autocast():
                for batch in loader:
                    batch = {k: v.to(self.device) for k, v in batch.items()}
                    output = self.model(batch)
                    terms = compute_joint_can_llm_loss(output, batch, self.config.loss_weights)
                    ablated = self.model(batch, ablate_can_tokens="zero")
                    n = len(batch["input_ids"])
                    total += float(terms["total_loss"]) * n
                    intact += float(terms["lm_loss"]) * n
                    zero += float(weighted_causal_lm_loss(ablated.logits, batch["labels"], batch["loss_weights"])) * n
                    count += n
        finally:
            self.model.train(was_training)
        return dict(val_loss=total / count, val_lm_loss_intact=intact / count, val_lm_loss_ablate_zero=zero / count,
                    modality_grounding_delta=(zero - intact) / count)

    def train_stage(self, stage_cfg):
        if stage_cfg.stage in (2, 3) and not hasattr(self.model.qwen, "peft_config"):
            self.model.apply_lora(LoRASetupConfig())
        self.model.configure_training_stage(stage_cfg.stage)
        checkpointing = self.config.gradient_checkpointing and stage_cfg.stage in (2, 3)
        if checkpointing:
            if not hasattr(self.model.qwen, "_require_grads_hook"):
                self.model.qwen.enable_input_require_grads()
            if hasattr(self.model.qwen, "activation_checkpointing_enable"):
                self.model.qwen.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            else:
                self.model.qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            if hasattr(self.model.qwen, "activation_checkpointing_disable"):
                self.model.qwen.activation_checkpointing_disable()
            else:
                self.model.qwen.gradient_checkpointing_disable()
            if hasattr(self.model.qwen, "_require_grads_hook"):
                self.model.qwen.disable_input_require_grads()
        dataset = self._dataset(self.train_windows, self.calibrator, stage_cfg)
        sampler = None
        if stage_cfg.batch_size >= 3 and any(dataset.window_labels) and not all(dataset.window_labels):
            try:
                sampler = StratifiedCANBatchSampler(dataset, stage_cfg.batch_size, seed=self.config.seed)
            except ValueError:
                # E.g. batch_size=4 cannot represent the required 30..40% share.
                sampler = None
        loader_args = dict(collate_fn=CANMultimodalCollator(self.model.tokenizer), num_workers=0)
        if sampler is not None:
            loader = DataLoader(dataset, batch_sampler=sampler, **loader_args)
        else:
            loader = DataLoader(dataset, batch_size=stage_cfg.batch_size, shuffle=True,
                generator=torch.Generator().manual_seed(self.config.seed), **loader_args)
        groups = [dict(params=[p for p in self.model.can_bridge.parameters() if p.requires_grad], lr=stage_cfg.bridge_lr, name="can_bridge")]
        lora = [p for p in self.model.qwen.parameters() if p.requires_grad]
        if lora:
            groups.append(dict(params=lora, lr=stage_cfg.lora_lr, name="qwen_lora"))
        optimizer = torch.optim.AdamW(groups, weight_decay=stage_cfg.weight_decay)
        steps_per_epoch = math.ceil(len(loader) / stage_cfg.grad_accum_steps)
        total_steps = min(stage_cfg.max_steps or math.inf, stage_cfg.epochs * steps_per_epoch)
        warmup = min(int(total_steps), math.ceil(total_steps * stage_cfg.warmup_ratio))
        def schedule(step):
            if step < warmup:
                return (step + 1) / max(1, warmup)
            progress = (step - warmup) / max(1, total_steps - warmup)
            return .5 * (1 + math.cos(math.pi * min(1., progress)))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        history, step = [], 0
        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        for epoch in range(stage_cfg.epochs):
            dataset.set_epoch(epoch)
            if sampler is not None:
                sampler.set_epoch(epoch)
            accum = {}
            for index, batch in enumerate(loader):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                # The last partial accumulation group receives full mean weight.
                group_start = (index // stage_cfg.grad_accum_steps) * stage_cfg.grad_accum_steps
                divisor = min(stage_cfg.grad_accum_steps, len(loader) - group_start)
                with self._autocast():
                    terms = compute_joint_can_llm_loss(self.model(batch), batch, self.config.loss_weights)
                if not all(torch.isfinite(v) for v in terms.values()):
                    raise FloatingPointError("nonfinite training objective")
                (terms["total_loss"] / divisor).backward()
                for key, value in terms.items():
                    accum[key] = accum.get(key, 0.) + float(value.detach()) / divisor
                if (index + 1) % stage_cfg.grad_accum_steps == 0 or index + 1 == len(loader):
                    norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), stage_cfg.max_grad_norm, error_if_nonfinite=True)
                    rates = [g["lr"] for g in optimizer.param_groups]
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    history.append(dict(step=step, epoch=epoch, **accum, learning_rates=rates, grad_norm=float(norm)))
                    accum = {}
                    if step >= total_steps:
                        break
            if step >= total_steps:
                break
        result = dict(stage=stage_cfg.stage, optimizer_steps=step, steps=history,
            parameter_summary=self.model.trainable_parameter_summary(), stratified_batches=sampler is not None,
            augmentation_failures=dataset.augmentation_failures, **self._validate(stage_cfg))
        self.history.append(result)
        return result

    def calibrate_thresholds_on_val(self, val_windows=None, val_calibrator=None, *, target_max_fpr=None):
        from ..evaluation.benchmark_runner import ensure_labeled_evaluation_windows, predict_can_windows
        from ..evaluation.metrics import select_threshold
        windows = self.val_windows if val_windows is None else list(val_windows)
        cal = self.val_calibrator if val_calibrator is None else val_calibrator
        windows, cals = ensure_labeled_evaluation_windows(windows, cal, seed=self.config.seed + 2000)
        truth = [bool(w.is_attack.any()) for w in windows]
        if len(set(truth)) != 2:
            raise ValueError("validation calibration requires normal and attack windows")
        prediction = predict_can_windows(self.model, windows, cals)
        fpr = self.config.target_max_fpr if target_max_fpr is None else target_max_fpr
        wt, wm = select_threshold(truth, prediction["win_probs"], fpr)
        ft, fm = select_threshold(np.concatenate([w.is_attack for w in windows]), np.concatenate(prediction["frame_probs"]), fpr)
        self.model.calibration_thresholds = dict(window_threshold=wt, frame_threshold=ft)
        return dict(**self.model.calibration_thresholds, window_metrics=wm, frame_metrics=fm, validation_windows=len(windows))

    def run_full_curriculum(self, stages=(1, 2, 3), *, export_checkpoint=True):
        stages = tuple(stages)
        if not stages or stages != tuple(sorted(set(stages))) or any(s not in (1, 2, 3) for s in stages):
            raise ValueError("stages must be a nonempty increasing subset of (1, 2, 3)")
        for stage in stages:
            self.train_stage(getattr(self.config, f"stage{stage}"))
        calibration = self.calibrate_thresholds_on_val()
        root = Path(self.config.output_root)
        if Path(self.config.run_id).name != self.config.run_id or self.config.run_id in ("", ".", ".."):
            raise ValueError("run_id must be a single directory name")
        summary = dict(run_id=self.config.run_id, config=self.config.to_dict(), stages=self.history, calibration=calibration)
        if export_checkpoint:
            destination = root / "exported_adapters" / self.config.run_id
            metadata = {"run_id": self.config.run_id, "training_seed": self.config.seed,
                        "compact_base_seed": getattr(self.model, "compact_base_seed", None)}
            if metadata["compact_base_seed"] is not None:
                metadata["compact_qwen_config"] = self.model.qwen.config.to_dict()
            summary["export"] = save_git_portable_checkpoint(self.model, destination,
                max_shard_size_bytes=min(self.config.max_shard_size_bytes, 40 * 1024 * 1024 - 1),
                extra_metadata=metadata)
            summary["checkpoint_dir"] = str(destination)
        report = root / "reports" / self.config.run_id / "training_history.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        return summary
