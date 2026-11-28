"""Float32, mask-aware objectives for all three curriculum stages."""
from dataclasses import dataclass
from typing import Mapping, TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

if TYPE_CHECKING:
    from ..models.qwen_multimodal import CANQwenOutput


@dataclass
class LossWeightsConfig:
    lm_weight: float = 1.0
    win_bce_weight: float = 1.0
    attack_ce_weight: float = 0.5
    frame_focal_weight: float = 2.0
    focal_gamma: float = 2.0
    focal_alpha: float = 0.75


def weighted_causal_lm_loss(logits, labels, loss_weights=None) -> Tensor:
    targets = labels[:, 1:]
    valid = targets != -100
    if not valid.any():
        # A differentiable zero without upcasting the full vocabulary tensor.
        return logits[..., :0].float().sum()
    weights = torch.ones_like(targets, dtype=torch.float32) if loss_weights is None else loss_weights[:, 1:].float()
    active_weights = weights[valid]
    # Exclude masked positions before allocating float32 cross-entropy chunks.
    valid_logits, valid_targets = logits[:, :-1][valid], targets[valid]
    losses = torch.cat([F.cross_entropy(valid_logits[i:i + 256].float(), valid_targets[i:i + 256],
                                       reduction="none") for i in range(0, len(valid_targets), 256)])
    return (losses * active_weights).sum() / active_weights.sum().clamp_min(1.0)


def masked_frame_focal_loss(frame_logits, frame_labels, frame_mask, *, gamma=2.0, alpha=0.75) -> Tensor:
    valid = frame_mask.bool()
    logits, targets = frame_logits.float()[valid], frame_labels.float()[valid]
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.where(targets.bool(), logits.sigmoid(), 1 - logits.sigmoid())
    at = torch.where(targets.bool(), alpha, 1 - alpha)
    return (at * (1 - pt).pow(gamma) * bce).sum() / valid.sum().clamp_min(1.0)


def compute_joint_can_llm_loss(output: "CANQwenOutput", batch: Mapping, cfg=None) -> dict[str, Tensor]:
    cfg = cfg or LossWeightsConfig()
    lm = weighted_causal_lm_loss(output.logits, batch["labels"], batch.get("loss_weights"))
    win = F.binary_cross_entropy_with_logits(output.win_logit.float(), batch["win_labels"].float())
    attack = F.cross_entropy(output.attack_type_logits.float(), batch["attack_type_labels"].long())
    frame = masked_frame_focal_loss(output.frame_logits, batch["frame_labels"], batch["frame_mask"],
                                    gamma=cfg.focal_gamma, alpha=cfg.focal_alpha)
    total = cfg.lm_weight * lm + cfg.win_bce_weight * win + cfg.attack_ce_weight * attack + cfg.frame_focal_weight * frame
    return dict(total_loss=total, lm_loss=lm, win_loss=win, attack_type_loss=attack, frame_loss=frame)
