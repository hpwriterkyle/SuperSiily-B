"""Bidirectional CAN representation, auxiliary IDS, and Qwen soft tokens."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class CANBridgeConfig:
    window_size: int = 64
    d_cont: int = 22
    d_can: int = 512
    num_layers: int = 4
    num_heads: int = 8
    ffn_intermediate_size: int = 1536
    num_rbf_kernels: int = 16
    d_llm: int = 2048
    num_attack_types: int = 6
    dropout: float = 0.05
    detach_aux_cue: bool = True

    def __post_init__(self):
        if self.num_heads < 1 or self.d_can < 1 or self.d_can % self.num_heads:
            raise ValueError("d_can must be positive and divisible by num_heads")
        if self.num_layers < 1:
            raise ValueError("num_layers must be >= 1 (production default: 4)")
        if not 1 <= self.window_size <= 64:
            raise ValueError("window_size must be in 1..64")
        if min(self.d_cont, self.d_llm, self.ffn_intermediate_size, self.num_rbf_kernels) < 1:
            raise ValueError("feature dimensions must be positive")
        if self.num_attack_types != 6 or not 0 <= self.dropout < 1:
            raise ValueError("expected six attack types and dropout in [0, 1)")


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim, out_dim=None, dropout=0.0):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim)
        self.up_proj = nn.Linear(dim, hidden_dim)
        self.down_proj = nn.Linear(hidden_dim, out_dim or dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class FrameStem(nn.Module):
    def __init__(self, config: CANBridgeConfig):
        super().__init__()
        self.config = config
        self.id_embedding = nn.Embedding(16, 32)
        self.slot_embedding = nn.Embedding(64, 64)
        self.dlc_embedding = nn.Embedding(9, 32)
        self.byte_embedding = nn.Embedding(257, 32, padding_idx=256)
        self.bit_projection = nn.Linear(64, 128)
        self.fusion = nn.Linear(config.d_cont + 256 + 64 + 32 + 256 + 128, config.d_can)
        self.norm = RMSNorm(config.d_can)
        self.pos_emb = nn.Parameter(torch.empty(1, config.window_size, config.d_can))
        self.cls_token = nn.Parameter(torch.empty(1, 1, config.d_can))
        nn.init.normal_(self.pos_emb, std=.02)
        nn.init.normal_(self.cls_token, std=.02)

    def forward(self, cont_feats, id_nibbles, local_slot_id, dlc, payload_bytes, payload_bits, frame_mask):
        if cont_feats.shape[1:] != (self.config.window_size, self.config.d_cont):
            raise ValueError("continuous features must match configured [B, W, d_cont]")
        dtype = self.fusion.weight.dtype
        views = [cont_feats.to(dtype), self.id_embedding(id_nibbles).flatten(-2),
                 self.slot_embedding(local_slot_id), self.dlc_embedding(dlc),
                 self.byte_embedding(payload_bytes).flatten(-2), self.bit_projection(payload_bits.to(dtype))]
        x = self.norm(self.fusion(torch.cat(views, dim=-1))) + self.pos_emb
        x = x.masked_fill(~frame_mask.bool().unsqueeze(-1), 0)
        return torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)


class BidirectionalRelationalMHA(nn.Module):
    def __init__(self, config: CANBridgeConfig):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.d_can // config.num_heads
        self.qkv = nn.Linear(config.d_can, 3 * config.d_can)
        self.out_proj = nn.Linear(config.d_can, config.d_can)
        self.time_projection = nn.Linear(config.num_rbf_kernels, config.num_heads, bias=False)
        self.register_buffer("rbf_centers", torch.linspace(-5., 1., config.num_rbf_kernels))
        self.beta_same_id = nn.Parameter(torch.zeros(config.num_heads))
        self.dropout = nn.Dropout(config.dropout)

    @staticmethod
    def same_id_matrix(raw_can_ids, frame_mask):
        valid = frame_mask.bool()
        return ((raw_can_ids[:, :, None] == raw_can_ids[:, None, :])
                & valid[:, :, None] & valid[:, None, :])

    def relational_bias(self, timestamps, raw_can_ids, frame_mask):
        # Keep time subtraction and RBF evaluation out of reduced precision.
        with torch.autocast(device_type=timestamps.device.type, enabled=False):
            dt = (timestamps[:, :, None].float() - timestamps[:, None, :].float()).abs().clamp_min(0.)
            log_dt = torch.log10(dt + 1e-5)
            rbf = torch.exp(-(log_dt[..., None] - self.rbf_centers.float()).square())
            bias = F.linear(rbf, self.time_projection.weight.float()).permute(0, 3, 1, 2)
            same_id = self.same_id_matrix(raw_can_ids, frame_mask)
            bias = bias + self.beta_same_id.float()[None, :, None, None] * same_id[:, None].float()
            pair_mask = frame_mask[:, None, :, None].bool() & frame_mask[:, None, None, :].bool()
            return bias.masked_fill(~pair_mask, 0.)

    def forward(self, x, timestamps, raw_can_ids, frame_mask, output_attentions=False):
        b, length, dim = x.shape
        token_mask = torch.cat((torch.ones(b, 1, dtype=torch.bool, device=x.device), frame_mask.bool()), dim=1)
        q, k, v = self.qkv(x).view(b, length, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        with torch.autocast(device_type=x.device.type, enabled=False):
            scores = (q.float() @ k.float().transpose(-2, -1)) * self.head_dim ** -.5
            scores = scores + F.pad(self.relational_bias(timestamps, raw_can_ids, frame_mask), (1, 0, 1, 0))
            scores = scores.masked_fill(~token_mask[:, None, None, :], -1e9)
            attention = scores.softmax(dim=-1).masked_fill(~token_mask[:, None, :, None], 0.)
        values = self.dropout(attention.to(v.dtype)) @ v
        out = self.out_proj(values.transpose(1, 2).reshape(b, length, dim))
        out = out.masked_fill(~token_mask.unsqueeze(-1), 0.)
        return out, attention if output_attentions else None


class _EncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_can)
        self.attn = BidirectionalRelationalMHA(config)
        self.ffn_norm = RMSNorm(config.d_can)
        self.ffn = SwiGLU(config.d_can, config.ffn_intermediate_size, dropout=config.dropout)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, timestamps, raw_can_ids, frame_mask, output_attentions):
        update, attention = self.attn(self.attn_norm(x), timestamps, raw_can_ids, frame_mask, output_attentions)
        x = x + self.dropout(update)
        x = x + self.ffn(self.ffn_norm(x))
        mask = F.pad(frame_mask.bool(), (1, 0), value=True)
        return x.masked_fill(~mask.unsqueeze(-1), 0.), attention


class BidirectionalCANEncoder(nn.Module):
    def __init__(self, config: CANBridgeConfig):
        super().__init__()
        self.layers = nn.ModuleList([_EncoderLayer(config) for _ in range(config.num_layers)])
        self.norm = RMSNorm(config.d_can)

    def forward(self, x, timestamps, raw_can_ids, frame_mask, output_attentions=False):
        attentions = []
        for layer in self.layers:
            x, attention = layer(x, timestamps, raw_can_ids, frame_mask, output_attentions)
            if output_attentions:
                attentions.append(attention)
        return self.norm(x), tuple(attentions) if output_attentions else None


class AuxIDSHead(nn.Module):
    def __init__(self, config: CANBridgeConfig):
        super().__init__()
        d = config.d_can
        self.frame_mlp = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 1))
        self.pooled_mlp = nn.Sequential(nn.Linear(3 * d + 1, d), nn.SiLU())
        self.window_head = nn.Linear(d, 1)
        self.attack_type_head = nn.Linear(d, config.num_attack_types)

    def forward(self, h_cls, h_frames, frame_mask):
        valid = frame_mask.bool()
        frame_logits = self.frame_mlp(torch.cat((h_frames, h_cls[:, None].expand_as(h_frames)), -1)).squeeze(-1)
        frame_logits = frame_logits.masked_fill(~valid, 0.)
        mean = h_frames.masked_fill(~valid[..., None], 0.).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        maximum = h_frames.masked_fill(~valid[..., None], torch.finfo(h_frames.dtype).min).amax(1)
        maximum = torch.where(valid.any(1, keepdim=True), maximum, 0.)
        max_logit = frame_logits.masked_fill(~valid, torch.finfo(frame_logits.dtype).min).amax(1)
        max_logit = torch.where(valid.any(1), max_logit, 0.)
        pooled = self.pooled_mlp(torch.cat((h_cls, mean, maximum, max_logit[:, None]), -1))
        # An additive path avoids diluting a single anomalous frame by W.
        win_logit = self.window_head(pooled).squeeze(-1) + max_logit
        return win_logit, self.attack_type_head(pooled), frame_logits


class CANToQwenProjector(nn.Module):
    def __init__(self, config: CANBridgeConfig):
        super().__init__()
        self.config = config
        self.projection = nn.Sequential(SwiGLU(config.d_can, config.ffn_intermediate_size, dropout=config.dropout),
                                        nn.Linear(config.d_can, config.d_llm), RMSNorm(config.d_llm))
        self.anchor_embeds = nn.Parameter(torch.zeros(1 + config.window_size, config.d_llm))
        self.anchor_scale = nn.Parameter(torch.tensor(1.))
        self.cue_mlp = nn.Sequential(nn.Linear(3, config.d_can), nn.SiLU(), nn.Linear(config.d_can, config.d_llm))

    @torch.no_grad()
    def init_anchors_from_tokenizer(self, tokenizer, embed_tokens):
        labels = ["CLS", *(f"#{i:02d}" for i in range(self.config.window_size))]
        for i, label in enumerate(labels):
            ids = tokenizer.encode(label, add_special_tokens=False)
            if not ids:
                raise ValueError(f"empty anchor encoding: {label}")
            ids = torch.tensor(ids, device=embed_tokens.weight.device, dtype=torch.long)
            self.anchor_embeds[i].copy_(embed_tokens(ids).float().mean(0).to(self.anchor_embeds))

    def forward(self, hidden_states, win_logit, frame_logits, frame_mask):
        p_win = win_logit.sigmoid()
        p_frame = frame_logits.sigmoid().masked_fill(~frame_mask.bool(), 0.)
        p_token = torch.cat((p_win[:, None], p_frame), 1)
        cue = torch.stack((p_token, p_win[:, None].expand_as(p_token),
                           p_frame.amax(1, keepdim=True).expand_as(p_token)), -1)
        if self.config.detach_aux_cue:
            cue = cue.detach()
        projected = self.projection(hidden_states)
        return (projected + self.anchor_scale * self.anchor_embeds[:hidden_states.shape[1]]
                + self.cue_mlp(cue.to(self.cue_mlp[0].weight.dtype))).to(projected.dtype)


@dataclass
class CANBridgeOutput:
    h_cls: torch.Tensor
    h_frames: torch.Tensor
    projected_tokens: torch.Tensor
    win_logit: torch.Tensor
    attack_type_logits: torch.Tensor
    frame_logits: torch.Tensor
    attentions: tuple[torch.Tensor, ...] | None = None


class CANBridgeHead(nn.Module):
    feature_keys = ("cont_feats", "id_nibbles", "local_slot_id", "dlc", "payload_bytes", "payload_bits",
                    "timestamps", "raw_can_ids", "frame_mask")

    def __init__(self, config: CANBridgeConfig | None = None):
        super().__init__()
        self.config = config or CANBridgeConfig()
        self.stem = FrameStem(self.config)
        self.encoder = BidirectionalCANEncoder(self.config)
        self.aux_head = AuxIDSHead(self.config)
        self.projector = CANToQwenProjector(self.config)

    def forward(self, cont_feats=None, id_nibbles=None, local_slot_id=None, dlc=None, payload_bytes=None,
                payload_bits=None, timestamps=None, raw_can_ids=None, frame_mask=None, *, output_attentions=False):
        if isinstance(cont_feats, Mapping):
            return self(**{k: cont_feats[k] for k in self.feature_keys}, output_attentions=output_attentions)
        x = self.stem(cont_feats, id_nibbles, local_slot_id, dlc, payload_bytes, payload_bits, frame_mask)
        x, attentions = self.encoder(x, timestamps, raw_can_ids, frame_mask, output_attentions)
        win, attack, frame = self.aux_head(x[:, 0], x[:, 1:], frame_mask)
        projected = self.projector(x, win, frame, frame_mask)
        return CANBridgeOutput(x[:, 0], x[:, 1:], projected, win, attack, frame, attentions)
