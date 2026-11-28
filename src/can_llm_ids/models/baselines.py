"""Classical and supervised neural CAN baselines with identical input contracts."""
from __future__ import annotations

from types import SimpleNamespace
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from ..data.augmentations import CounterfactualTwinEngine, HardBenignTransientTwin, SyncedIDPermutation, ClockRateScaling
from ..features.calibrator import OnlineVehicleCalibrator
from ..features.tokenizer import CANFrameTokenizer, FEATURE_INDEX
from .can_bridge import CANBridgeConfig, CANBridgeHead, FrameStem, AuxIDSHead


def matching_calibrators(windows, calibrator=None):
    if calibrator is None:
        return [OnlineVehicleCalibrator.uncalibrated() for _ in windows]
    if isinstance(calibrator, OnlineVehicleCalibrator):
        return [calibrator.copy() for _ in windows]
    result = list(calibrator)
    if len(result) != len(windows):
        raise ValueError("one calibrator per window is required")
    return [c.copy() for c in result]


def prepare_supervised_window_dataset(windows, calibrator=None, *, construct_twins_if_needed=True,
                                      permutation_probability=.5, clock_probability=.3, seed=0):
    """Return copied windows and paired frozen calibrators; never fit on a window.

    Unsupported twin layouts are reported, not silently relabeled. Existing
    supervised mixtures are preserved. Augmentations synchronize calibration.
    """
    windows = list(windows)
    if not windows or any(not 0 < len(w) <= 64 for w in windows):
        raise ValueError("nonempty windows of at most 64 frames are required")
    calibrators = matching_calibrators(windows, calibrator)
    result, cals, failures = [], [], []
    engine, benign = CounterfactualTwinEngine(seed=seed), HardBenignTransientTwin(seed=seed)
    needs_twins = construct_twins_if_needed and not any(w.is_attack.any() for w in windows)
    for w, cal in zip(windows, calibrators):
        pairs = [w.copy()]
        if needs_twins:
            for kind in ("hard_benign", *engine.attack_types):
                try:
                    if kind == "hard_benign":
                        try:
                            twin = benign.generate(w, calibrator=cal)
                        except ValueError:
                            twin = benign.generate(w, calibrator=cal, acceleration=False)
                    else:
                        twin = engine.generate(w, kind, calibrator=cal)
                    pairs.append(twin)
                except ValueError as exc:
                    failures.append(f"{kind}: {exc}")
        result.extend(pairs)
        cals.extend(cal.copy() for _ in pairs)
    if failures:
        warnings.warn(f"Skipped {len(failures)} unsupported twins; first: {failures[0]}", RuntimeWarning, stacklevel=2)
    permutation = SyncedIDPermutation(permutation_probability, seed=seed)
    clock = ClockRateScaling(clock_probability, seed=seed + 1)
    for i, (w, cal) in enumerate(zip(result, cals)):
        w, cal, _ = permutation.apply(w, cal)
        result[i], cals[i], _ = clock.apply(w, cal)
    return result, cals


def feature_tensors(windows, calibrator=None, window_size=64):
    cals = matching_calibrators(windows, calibrator)
    rows = [CANFrameTokenizer(c, window_size)(w) for w, c in zip(windows, cals)]
    if not rows:
        raise ValueError("at least one window is required")
    return {k: torch.from_numpy(np.stack([row[k] for row in rows])) for k in rows[0]}


def supervision(windows, window_size=64):
    labels = torch.zeros(len(windows), window_size)
    attacks = []
    for i, w in enumerate(windows):
        labels[i, :len(w)] = torch.from_numpy(w.is_attack.astype(np.float32))
        types = w.attack_types[w.is_attack].astype(int)
        attacks.append(int(np.bincount(types, minlength=6).argmax()) if len(types) else 0)
    return labels.amax(1), torch.tensor(attacks), labels


class RandomBaseline:
    @staticmethod
    def analytical_roc_auc():
        return .5

    @staticmethod
    def analytical_coinflip_f1(prevalence):
        if not 0 <= prevalence <= 1:
            raise ValueError("prevalence must be in [0, 1]")
        return 2 * prevalence / (prevalence + .5)

    @staticmethod
    def analytical_prevalence_matched_f1(prevalence):
        if not 0 <= prevalence <= 1:
            raise ValueError("prevalence must be in [0, 1]")
        return float(prevalence)

    def predict(self, windows, seed=0):
        rng = np.random.default_rng(seed)
        return dict(win_probs=rng.random(len(windows)), frame_probs=[rng.random(len(w)) for w in windows])


class StatEntropyIDS:
    feature_names = ("r_id", "z_id", "constant_bit_violation", "counter_violation", "hamming_distance",
                     "payload_entropy", "dt_zscore", "uds", "arbitration_priority")

    def __init__(self, *, construct_twins_if_needed=True):
        self.construct_twins_if_needed = construct_twins_if_needed
        self.window_threshold = self.frame_threshold = .5

    def _features(self, windows, calibrator):
        rows = []
        for w, c in zip(windows, matching_calibrators(windows, calibrator)):
            x = CANFrameTokenizer(c)(w)["cont_feats"][:len(w), [FEATURE_INDEX[k] for k in self.feature_names]]
            x = x.copy()
            x[:, [0, 1, 6]] = np.abs(x[:, [0, 1, 6]])
            rows.append(x)
        pooled = np.stack([np.r_[x.mean(0), x.max(0), np.quantile(x, .95, axis=0)] for x in rows])
        return rows, pooled

    def fit(self, train_windows, calibrator=None, seed=0):
        windows, cals = prepare_supervised_window_dataset(train_windows, calibrator,
            construct_twins_if_needed=self.construct_twins_if_needed, seed=seed)
        rows, pooled = self._features(windows, cals)
        y = np.array([w.is_attack.any() for w in windows])
        self.supervised = len(np.unique(y)) == 2
        if self.supervised:
            self.window_model = make_pipeline(StandardScaler(), LogisticRegression(C=2., max_iter=1000, class_weight="balanced", random_state=seed))
            self.frame_model = make_pipeline(StandardScaler(), LogisticRegression(C=2., max_iter=1000, class_weight="balanced", random_state=seed))
            self.window_model.fit(pooled, y)
            self.frame_model.fit(np.concatenate(rows), np.concatenate([w.is_attack for w in windows]))
        else:
            if y.any():
                raise ValueError("unsupervised calibration requires normal windows")
            self.frame_mean = np.concatenate(rows).mean(0)
            self.frame_std = np.maximum(np.concatenate(rows).std(0), .05)
            self.window_mean, self.window_std = pooled.mean(0), np.maximum(pooled.std(0), .05)
        return self

    def predict(self, windows, calibrator=None):
        rows, pooled = self._features(windows, calibrator)
        if self.supervised:
            win = self.window_model.predict_proba(pooled)[:, 1]
            frame = [self.frame_model.predict_proba(x)[:, 1] for x in rows]
        else:
            def anomaly(x, mean, std):
                z = np.maximum(0, (x - mean) / std).max(-1)
                return 1 / (1 + np.exp(-np.clip(z - 3., -50, 50)))
            win = anomaly(pooled, self.window_mean, self.window_std)
            frame = [anomaly(x, self.frame_mean, self.frame_std) for x in rows]
        return dict(win_probs=win, frame_probs=frame, window_threshold=self.window_threshold, frame_threshold=self.frame_threshold)


class _SupervisedIDS(nn.Module):
    window_threshold = .5
    frame_threshold = .5

    def fit_supervised(self, train_windows, val_windows=None, calibrator=None, epochs=8, batch_size=16,
                       lr=1e-3, device=None, seed=0, *, val_calibrator=None):
        from ..training.losses import masked_frame_focal_loss
        from ..evaluation.metrics import select_threshold
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        torch.manual_seed(seed)
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.to(device)
        windows, cals = prepare_supervised_window_dataset(train_windows, calibrator, seed=seed)
        features = feature_tensors(windows, cals)
        win, attack, frame = supervision(windows)
        optimizer = torch.optim.AdamW((p for p in self.parameters() if p.requires_grad), lr=lr)
        self.history = []
        generator = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            self.train()
            total = 0.
            for indices in torch.randperm(len(windows), generator=generator).split(batch_size):
                batch = {k: v[indices].to(device) for k, v in features.items()}
                output = self(batch)
                loss = (F.binary_cross_entropy_with_logits(output.win_logit.float(), win[indices].to(device))
                    + .5 * F.cross_entropy(output.attack_type_logits.float(), attack[indices].to(device))
                    + 2 * masked_frame_focal_loss(output.frame_logits, frame[indices].to(device), batch["frame_mask"]))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                total += float(loss.detach()) * len(indices)
            self.history.append(total / len(windows))
        if val_windows is not None and len(val_windows):
            vc = val_calibrator if val_calibrator is not None else (calibrator if isinstance(calibrator, OnlineVehicleCalibrator) else None)
            vw, vc = prepare_supervised_window_dataset(val_windows, vc, permutation_probability=0., clock_probability=0., seed=seed + 1)
            prediction = self.predict(vw, vc, device=device)
            self.window_threshold, _ = select_threshold([w.is_attack.any() for w in vw], prediction["win_probs"])
            self.frame_threshold, _ = select_threshold(np.concatenate([w.is_attack for w in vw]), np.concatenate(prediction["frame_probs"]))
        self.eval()
        return self

    @torch.no_grad()
    def predict(self, windows, calibrator=None, batch_size=32, device=None):
        windows = list(windows)
        device = torch.device(device or next(self.parameters()).device)
        self.to(device)
        was_training = self.training
        self.eval()
        cals = matching_calibrators(windows, calibrator)
        wp, fp = [], []
        try:
            for start in range(0, len(windows), batch_size):
                subset = windows[start:start + batch_size]
                batch = {k: v.to(device) for k, v in feature_tensors(subset, cals[start:start + batch_size]).items()}
                output = self(batch)
                wp.extend(output.win_logit.float().sigmoid().cpu().tolist())
                fp.extend(row[:len(w)].cpu().numpy() for row, w in zip(output.frame_logits.float().sigmoid(), subset))
        finally:
            self.train(was_training)
        return dict(win_probs=np.asarray(wp), frame_probs=fp, window_threshold=self.window_threshold, frame_threshold=self.frame_threshold)


class _ResidualConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1, self.conv2 = nn.Conv1d(dim, dim, 3, padding=1), nn.Conv1d(dim, dim, 3, padding=1)

    def forward(self, x, mask):
        update = F.gelu(self.conv1(x)).masked_fill(~mask, 0.)
        return F.gelu(x + self.conv2(update)).masked_fill(~mask, 0.)


class ResCNNBiLSTMIDS(_SupervisedIDS):
    def __init__(self, d_model=64):
        super().__init__()
        config = CANBridgeConfig(d_can=d_model, num_heads=4, d_llm=64, ffn_intermediate_size=2 * d_model)
        self.stem = FrameStem(config)
        self.convs = nn.ModuleList([_ResidualConv(d_model) for _ in range(2)])
        self.lstm = nn.LSTM(d_model, d_model // 2, num_layers=2, bidirectional=True, batch_first=True)
        self.head = AuxIDSHead(config)

    def forward(self, batch=None, **kwargs):
        data = {**(batch or {}), **kwargs}
        mask = data["frame_mask"].bool()
        x = self.stem(**{k: data[k] for k in ("cont_feats", "id_nibbles", "local_slot_id", "dlc", "payload_bytes", "payload_bits", "frame_mask")})[:, 1:]
        x = x.transpose(1, 2)
        for conv in self.convs:
            x = conv(x, mask[:, None])
        packed = nn.utils.rnn.pack_padded_sequence(x.transpose(1, 2), mask.sum(1).clamp_min(1).cpu(), batch_first=True, enforce_sorted=False)
        packed, _ = self.lstm(packed)
        x, _ = nn.utils.rnn.pad_packed_sequence(packed, batch_first=True, total_length=mask.shape[1])
        x = x.masked_fill(~mask[..., None], 0.)
        cls = x.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        win, attack, frame = self.head(cls, x, mask)
        return SimpleNamespace(win_logit=win, attack_type_logits=attack, frame_logits=frame)


class PureCANTransformerIDS(_SupervisedIDS):
    def __init__(self, d_model=64):
        super().__init__()
        self.can_bridge = CANBridgeHead(CANBridgeConfig(d_can=d_model, d_llm=64, num_heads=4,
            num_layers=4, ffn_intermediate_size=3 * d_model))
        self.can_bridge.projector.requires_grad_(False)

    def forward(self, batch=None, **kwargs):
        data = {**(batch or {}), **kwargs}
        bridge = self.can_bridge
        x = bridge.stem(**{k: data[k] for k in ("cont_feats", "id_nibbles", "local_slot_id", "dlc", "payload_bytes", "payload_bits", "frame_mask")})
        x, _ = bridge.encoder(x, data["timestamps"], data["raw_can_ids"], data["frame_mask"])
        win, attack, frame = bridge.aux_head(x[:, 0], x[:, 1:], data["frame_mask"])
        return SimpleNamespace(win_logit=win, attack_type_logits=attack, frame_logits=frame)
