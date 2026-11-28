"""Qwen3.5 alignment and label-independent, dual-path CAN inference."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
import json

import torch
from torch import nn
from torch.nn import functional as F

from ..data.dataset import ensure_can_special_tokens
from ..features.tokenizer import CANFrameTokenizer
from ..schema import AlertOutput, AttackType
from .can_bridge import CANBridgeConfig, CANBridgeHead, CANBridgeOutput


@dataclass
class LoRASetupConfig:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = .05
    target_modules: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
        "gate_proj", "up_proj", "down_proj",
    )

    def __post_init__(self):
        if self.r < 1 or self.lora_alpha < 1 or not 0 <= self.lora_dropout < 1:
            raise ValueError("invalid LoRA rank, alpha or dropout")


@dataclass
class CANQwenOutput:
    logits: torch.Tensor
    bridge_output: CANBridgeOutput
    loss: torch.Tensor | None = None
    lm_loss: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None

    @property
    def win_logit(self):
        return self.bridge_output.win_logit

    @property
    def frame_logits(self):
        return self.bridge_output.frame_logits

    @property
    def attack_type_logits(self):
        return self.bridge_output.attack_type_logits


@dataclass
class DualPathPrediction:
    alert: AlertOutput
    fast_prediction: dict
    used_llm: bool
    raw_text: str | None = None
    used_fallback: bool = False


def build_compact_qwen35_config(*, vocab_size=600, hidden_size=128, num_hidden_layers=4,
                                num_attention_heads=4, num_key_value_heads=2, intermediate_size=None, **text_kwargs):
    """Real hybrid Qwen3.5 with a tiny disposable vision tower; no downloads."""
    from transformers import Qwen3_5Config, Qwen3_5TextConfig
    if hidden_size % num_attention_heads:
        raise ValueError("hidden_size must be divisible by num_attention_heads")
    head_dim = hidden_size // num_attention_heads
    options = dict(vocab_size=vocab_size, hidden_size=hidden_size,
                   intermediate_size=intermediate_size or hidden_size * 3,
                   num_hidden_layers=num_hidden_layers, num_attention_heads=num_attention_heads,
                   num_key_value_heads=num_key_value_heads, head_dim=head_dim,
                   linear_num_key_heads=num_key_value_heads, linear_num_value_heads=num_attention_heads,
                   linear_key_head_dim=head_dim, linear_value_head_dim=head_dim)
    options.update(text_kwargs)
    return Qwen3_5Config(text_config=Qwen3_5TextConfig(**options),
                        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
                                           out_hidden_size=hidden_size, num_position_embeddings=16))


def load_qwen35_backbone(model_name_or_path="Qwen/Qwen3.5-2B", *, config=None, load_in_4bit=False,
                         allow_modelscope_fallback=False, **kwargs):
    """Load HF weights, optionally retrying the same repository on ModelScope."""
    from transformers import Qwen3_5ForConditionalGeneration, BitsAndBytesConfig
    if config is not None:
        if load_in_4bit:
            raise ValueError("4-bit loading requires pretrained weights")
        return Qwen3_5ForConditionalGeneration(config, **kwargs)
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    try:
        return Qwen3_5ForConditionalGeneration.from_pretrained(model_name_or_path, **kwargs)
    except (OSError, ConnectionError):
        if not allow_modelscope_fallback or kwargs.get("local_files_only", False):
            raise
        from modelscope import snapshot_download
        local_path = snapshot_download(model_name_or_path)
        return Qwen3_5ForConditionalGeneration.from_pretrained(local_path, **kwargs)


@contextmanager
def _evaluating(module):
    states = [(child, child.training) for child in module.modules()]
    module.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for child, state in states:
            child.training = state


class CANQwenModel(nn.Module):
    def __init__(self, qwen, tokenizer, bridge_config: CANBridgeConfig | None = None,
                 *, can_bridge: CANBridgeHead | None = None, lora_config: LoRASetupConfig | None = None):
        super().__init__()
        self.qwen, self.tokenizer = qwen, tokenizer
        if hasattr(qwen.model, "visual"):
            visual = qwen.model.visual
            qwen.model.visual = None
            del visual
        d_llm = qwen.config.text_config.hidden_size
        config = replace(bridge_config or CANBridgeConfig(), d_llm=d_llm)
        if can_bridge is not None and can_bridge.config.d_llm != d_llm:
            raise ValueError("bridge d_llm must match qwen.config.text_config.hidden_size")
        self.can_bridge = can_bridge or CANBridgeHead(config)
        self.special_token_ids = ensure_can_special_tokens(tokenizer)
        old_n = qwen.get_input_embeddings().weight.shape[0]
        if len(tokenizer) > old_n:
            qwen.resize_token_embeddings(len(tokenizer), mean_resizing=False)
            with torch.no_grad():
                for embedding in (qwen.get_input_embeddings(), qwen.get_output_embeddings()):
                    weight = embedding.weight
                    weight[old_n:].copy_(weight[:old_n].float().mean(0).to(weight.dtype))
        embedding = qwen.get_input_embeddings()
        self.can_bridge.to(device=embedding.weight.device, dtype=embedding.weight.dtype)
        self.can_bridge.projector.init_anchors_from_tokenizer(tokenizer, embedding)
        self.calibration_thresholds = {"window_threshold": .5, "frame_threshold": .5}
        self.lora_setup_config = None
        self.training_stage = 1
        if lora_config is not None:
            self.apply_lora(lora_config)
        self.configure_training_stage(1)

    def apply_lora(self, lora_cfg: LoRASetupConfig):
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        if hasattr(self.qwen, "peft_config"):
            raise ValueError("LoRA is already installed")
        linear_names = {name.rsplit(".", 1)[-1] for name, module in self.qwen.model.language_model.named_modules()
                        if isinstance(module, nn.Linear)}
        targets = sorted(set(lora_cfg.target_modules) & linear_names)
        if not targets:
            raise ValueError("no requested LoRA linear modules exist in the language model")
        if getattr(self.qwen, "is_loaded_in_4bit", False):
            self.qwen = prepare_model_for_kbit_training(self.qwen, use_gradient_checkpointing=False)
        self.qwen = get_peft_model(self.qwen, LoraConfig(
            r=lora_cfg.r, lora_alpha=lora_cfg.lora_alpha, lora_dropout=lora_cfg.lora_dropout,
            target_modules=targets, bias="none", task_type=TaskType.CAUSAL_LM))
        self.lora_setup_config = replace(lora_cfg, target_modules=tuple(targets))
        self.configure_training_stage(self.training_stage)
        return self

    def configure_training_stage(self, stage: int):
        if stage not in (1, 2, 3):
            raise ValueError("stage must be 1, 2 or 3")
        self.training_stage = stage
        self.can_bridge.requires_grad_(True)
        peft_wrapped = hasattr(self.qwen, "peft_config")
        for name, parameter in self.qwen.named_parameters():
            parameter.requires_grad_(stage in (2, 3) and peft_wrapped and "lora_" in name)

    def trainable_parameter_summary(self) -> dict:
        def counts(module):
            return {"total": sum(p.numel() for p in module.parameters()),
                    "trainable": sum(p.numel() for p in module.parameters() if p.requires_grad)}
        return {"stage": self.training_stage, "can_bridge": counts(self.can_bridge),
                "qwen": counts(self.qwen), **counts(self)}

    def build_multimodal_inputs_embeds(self, input_ids, projected_tokens, *, attention_mask=None,
                                      position_ids=None, ablate_can_tokens="none"):
        """Return Qwen keyword inputs; sequence length and placeholder order stay fixed."""
        w = self.can_bridge.config.window_size
        cls_slots = input_ids == self.special_token_ids["<|can_cls|>"]
        frame_slots = input_ids == self.special_token_ids["<|can_frame|>"]
        if not ((cls_slots.sum(-1) == 1) & (frame_slots.sum(-1) == w)).all():
            raise ValueError(f"each row requires exactly 1 CAN CLS placeholder and {w} CAN frame placeholders")
        if projected_tokens.shape != (input_ids.shape[0], w + 1, self.can_bridge.config.d_llm):
            raise ValueError("projected_tokens must have shape [B, 1 + W, d_llm]")
        if ablate_can_tokens not in ("none", "zero", "shuffle"):
            raise ValueError("ablate_can_tokens must be none, zero or shuffle")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if attention_mask.shape != input_ids.shape or not attention_mask[cls_slots | frame_slots].bool().all():
            raise ValueError("CAN placeholders must occupy unmasked sequence positions")
        if ablate_can_tokens == "zero":
            projected_tokens = torch.zeros_like(projected_tokens)
        elif ablate_can_tokens == "shuffle":
            projected_tokens = torch.cat((projected_tokens[:, :1], projected_tokens[:, 1:].roll(1, dims=1)), dim=1)
        text_embeds = self.qwen.get_input_embeddings()(input_ids).clone()
        projected_tokens = projected_tokens.to(device=text_embeds.device, dtype=text_embeds.dtype)
        text_embeds[cls_slots] = projected_tokens[:, 0]
        text_embeds[frame_slots] = projected_tokens[:, 1:].reshape(-1, projected_tokens.shape[-1])
        if position_ids is None:
            pos = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
            position_ids = pos.unsqueeze(0).expand(3, *input_ids.shape).contiguous()
        if position_ids.shape != (3, *input_ids.shape):
            raise ValueError("position_ids must have shape [3, B, L]")
        return dict(inputs_embeds=text_embeds, attention_mask=attention_mask, position_ids=position_ids)

    @staticmethod
    def _batch(batch, kwargs):
        if batch is not None and not isinstance(batch, Mapping):
            raise TypeError("pass a batch mapping or explicit tensor keywords")
        return {**(batch or {}), **kwargs}

    def forward(self, batch=None, *, ablate_can_tokens="none", output_attentions=False, **kwargs):
        data = self._batch(batch, kwargs)
        bridge = self.can_bridge(data, output_attentions=output_attentions)
        inputs = self.build_multimodal_inputs_embeds(data["input_ids"], bridge.projected_tokens,
            attention_mask=data.get("attention_mask"), position_ids=data.get("position_ids"), ablate_can_tokens=ablate_can_tokens)
        output = self.qwen(**inputs, use_cache=False, return_dict=True)
        lm_loss = aux_loss = None
        if "labels" in data:
            labels = data["labels"][:, 1:]
            weights = data.get("loss_weights", (data["labels"] != -100).float())[:, 1:].float()
            weights = weights * (labels != -100)
            losses = F.cross_entropy(output.logits[:, :-1].float().reshape(-1, output.logits.shape[-1]),
                                     labels.reshape(-1), reduction="none").view_as(weights)
            lm_loss = (losses * weights).sum() / weights.sum().clamp_min(1.)
        terms = []
        if "win_labels" in data:
            terms.append(F.binary_cross_entropy_with_logits(bridge.win_logit.float(), data["win_labels"].float()))
        if "attack_type_labels" in data:
            terms.append(F.cross_entropy(bridge.attack_type_logits.float(), data["attack_type_labels"]))
        if "frame_labels" in data:
            # Masked focal loss keeps rare single-frame attacks from dilution.
            logits, targets = bridge.frame_logits.float(), data["frame_labels"].float()
            bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            pt = torch.where(targets.bool(), logits.sigmoid(), 1 - logits.sigmoid())
            valid = data["frame_mask"].bool()
            terms.append((bce * (1 - pt).square() * valid).sum() / valid.sum().clamp_min(1))
        if terms:
            aux_loss = sum(terms)
        losses = [loss for loss in (lm_loss, aux_loss) if loss is not None]
        return CANQwenOutput(output.logits, bridge, sum(losses) if losses else None, lm_loss, aux_loss)

    def predict_fast(self, batch=None, **kwargs) -> dict:
        data = self._batch(batch, kwargs)
        with _evaluating(self):
            bridge = self.can_bridge(data)
            win_p = bridge.win_logit.float().sigmoid()
            frame_p = bridge.frame_logits.float().sigmoid().masked_fill(~data["frame_mask"].bool(), 0.)
            return dict(win_probability=win_p, frame_probabilities=frame_p,
                        attack_type_probabilities=bridge.attack_type_logits.float().softmax(-1),
                        is_alert=win_p >= self.calibration_thresholds["window_threshold"], bridge_output=bridge)

    def generate_response(self, batch=None, *, max_new_tokens=640, ablate_can_tokens="none",
                          bridge_output=None, **kwargs) -> list[str]:
        """Accept inference batches (left padding); decode only generated IDs."""
        data = self._batch(batch, kwargs)
        with _evaluating(self):
            bridge = bridge_output if bridge_output is not None else self.can_bridge(data)
            inputs = self.build_multimodal_inputs_embeds(data["input_ids"], bridge.projected_tokens,
                attention_mask=data.get("attention_mask"), position_ids=data.get("position_ids"),
                ablate_can_tokens=ablate_can_tokens)
            # Qwen's generation computes/extends M-RoPE from the attention mask.
            # Supplying a fixed prompt position_ids here prevents correct extension.
            inputs.pop("position_ids")
            ids = self.qwen.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.tokenizer.eos_token_id)
            return self.tokenizer.batch_decode(ids, skip_special_tokens=True)

    def predict_and_explain(self, window, calibrator=None, task_type="T1_detect_localize_json", language="zh",
                            force_explain=False, max_new_tokens=640, user_prompt=None) -> DualPathPrediction:
        from ..explainer.task_factory import JSON_TASKS, TEMPLATES
        if task_type not in TEMPLATES or language not in ("zh", "en"):
            raise ValueError("unsupported task_type or language")
        if not len(window):
            raise ValueError("inference requires at least one valid frame")
        if user_prompt is not None:
            if not user_prompt.strip():
                raise ValueError("user_prompt must not be empty")
            if any(token in user_prompt for token in self.special_token_ids):
                raise ValueError("user_prompt must not contain reserved CAN tokens")
        device = next(self.can_bridge.parameters()).device
        features = CANFrameTokenizer(calibrator, self.can_bridge.config.window_size).encode_window(window)
        batch = {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in features.items()}
        fast = self.predict_fast(batch)
        probability = float(fast["win_probability"][0])
        triggered = bool(fast["is_alert"][0])
        indices = []
        if triggered:
            indices = (fast["frame_probabilities"][0, :len(window)] >= self.calibration_thresholds["frame_threshold"]).nonzero().flatten().tolist()
            if not indices:
                indices = [int(fast["frame_probabilities"][0, :len(window)].argmax())]
        attack = list(AttackType)[1 + int(fast["attack_type_probabilities"][0, 1:].argmax())] if triggered else AttackType.NORMAL
        fallback = AlertOutput(alert=triggered, severity="medium" if triggered else "none", attack_type=attack,
            confidence=probability if triggered else 1 - probability, anomalous_frame_indices=indices,
            target_can_ids=list(dict.fromkeys(f"0x{int(window.arbitration_ids[i]):03X}" for i in indices)),
            forensic_summary=("辅助 IDS 判定；尚无经过验证的语言模型取证解释。" if language == "zh"
                              else "Auxiliary IDS decision; no verified language-model forensic explanation."))
        if not (triggered or force_explain):
            return DualPathPrediction(fallback, fast, False)
        # Never render the teacher's labels or facts into the inference prompt.
        instruction = TEMPLATES[task_type][0 if language == "zh" else 6]
        instruction = instruction.format(frames=", ".join(f"#{i:02d}" for i in range(min(3, len(window)))))
        if user_prompt is not None:
            instruction += "\n" + user_prompt.strip()
        if task_type in JSON_TASKS:
            instruction += "\nSchema: alert, severity, attack_type, confidence, anomalous_frame_indices, target_can_ids, forensic_summary."
        if task_type == "T8_fast_soc_alert":
            instruction += "\nCompact single-line JSON."
        if task_type == "T3_dbc_grounded_explain":
            from dataclasses import asdict
            instruction += "\n" + json.dumps({f"0x{k:03X}": asdict(v) for k, v in window.dbc_messages.items()}, ensure_ascii=False)
        block = "<|can_start|><|can_cls|>" + "<|can_frame|>" * self.can_bridge.config.window_size + "<|can_end|>"
        system = ("你是 CAN 总线取证助手。仅依据多模态数据与静态定义作答，区分测量、推断和未知。" if language == "zh"
                  else "You are a CAN forensic assistant. Ground answers in multimodal observations and static definitions; distinguish measurements, inference and unknowns.")
        prompt = self.tokenizer.apply_chat_template(
            [dict(role="system", content=system), dict(role="user", content=instruction + "\n" + block)],
            tokenize=False, add_generation_prompt=True)
        batch["input_ids"] = torch.tensor([self.tokenizer.encode(prompt, add_special_tokens=False)], device=device)
        batch["attention_mask"] = torch.ones_like(batch["input_ids"])
        raw = self.generate_response(batch, max_new_tokens=max_new_tokens, bridge_output=fast["bridge_output"])[0]
        try:
            alert = AlertOutput.from_llm_output(raw)
            if any(i < 0 or i >= len(window) for i in alert.anomalous_frame_indices):
                raise ValueError("LLM localized padding")
            if alert.alert:
                target_set = {int(value, 16) for value in alert.target_can_ids}
                actual_ids = {int(window.arbitration_ids[i]) for i in alert.anomalous_frame_indices}
                if target_set != actual_ids:
                    matched = [i for i in alert.anomalous_frame_indices
                               if int(window.arbitration_ids[i]) in target_set]
                    if not matched:
                        raise ValueError("LLM target IDs disagree with localized frames")
                    matched_ids = list(dict.fromkeys(f"0x{int(window.arbitration_ids[i]):03X}" for i in matched))
                    alert = AlertOutput.model_validate({**alert.model_dump(),
                        "anomalous_frame_indices": matched, "target_can_ids": matched_ids})
        except ValueError:
            return DualPathPrediction(fallback, fast, True, raw, True)
        return DualPathPrediction(alert, fast, True, raw, False)
