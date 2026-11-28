"""WP2 data pipeline: immutable plans, independently encoded targets and masks.

Split sessions before passing windows here. Supply frozen calibrators from
independent normal preambles; this module NEVER fits on training/eval windows.
Call set_epoch on dataset and sampler before creating each epoch's workers.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ..schema import AttackType
from ..features.calibrator import OnlineVehicleCalibrator
from ..features.tokenizer import CANFrameTokenizer
from ..explainer.task_factory import MultimodalTaskFactory, STAGE1_TASKS, TASK_PROBABILITIES
from .augmentations import CounterfactualTwinEngine, HardBenignTransientTwin, SyncedIDPermutation, ClockRateScaling


SPECIAL_CAN_TOKENS = ("<|can_start|>", "<|can_cls|>", "<|can_frame|>", "<|can_end|>")


def ensure_can_special_tokens(tokenizer):
    """Idempotently register tokens without dropping existing special tokens."""
    # Transformers 5 renamed additional_special_tokens to extra_special_tokens.
    attribute = "extra_special_tokens" if hasattr(tokenizer, "extra_special_tokens") else "additional_special_tokens"
    existing = list(getattr(tokenizer, attribute, []))
    tokenizer.add_special_tokens({attribute: list(dict.fromkeys([*existing, *SPECIAL_CAN_TOKENS]))})
    result = {token: int(tokenizer.convert_tokens_to_ids(token)) for token in SPECIAL_CAN_TOKENS}
    if len(set(result.values())) != 4 or any(tokenizer.encode(t, add_special_tokens=False) != [i] for t, i in result.items()):
        raise ValueError("CAN placeholders must each encode as one distinct special token")
    return result


def build_offline_tokenizer():
    """Local byte-complete BPE + ChatML; no downloads, files or model weights.

    This tiny tokenizer is for alignment tests, not production compression.
    Token count budgets must be checked against the actual deployed tokenizer.
    """
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    from transformers import PreTrainedTokenizerFast
    backend = Tokenizer(models.BPE(unk_token="<|unk|>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    special = ["<|pad|>", "<|unk|>", "<|im_start|>", "<|im_end|>", *SPECIAL_CAN_TOKENS]
    trainer = trainers.BpeTrainer(vocab_size=512, special_tokens=special,
                                 initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    backend.train_from_iterator([
        'system user assistant CAN alert attack_type anomalous_frame_indices target_can_ids severity confidence forensic_summary',
        'true false Normal DoS Fuzzy Spoofing Replay Masquerade 0x0123456789ABCDEF #00 #63',
        '通信 周期 校验 计数器 异常 正常 unknown evidence measured frame interval sensor',
    ], trainer=trainer)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<|unk|>",
        pad_token="<|pad|>", eos_token="<|im_end|>", additional_special_tokens=special[2:])
    tokenizer.chat_template = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    ensure_can_special_tokens(tokenizer)
    return tokenizer


def encode_task(task, tokenizer, *, window_size=64, token_ids=None):
    """No truncation: either keep the complete CAN block/target or fail upstream."""
    if not tokenizer.is_fast:
        raise ValueError("offset-based supervision requires a fast tokenizer")
    ids = token_ids or ensure_can_special_tokens(tokenizer)
    prompt = tokenizer.encode(task.prompt_prefix, add_special_tokens=False)
    assert prompt.count(ids["<|can_cls|>"]) == 1
    assert prompt.count(ids["<|can_frame|>"]) == window_size
    assert prompt.count(ids["<|can_start|>"]) == prompt.count(ids["<|can_end|>"]) == 1
    text = task.assistant_target + "<|im_end|>\n"
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    target, offsets = encoded["input_ids"], encoded["offset_mapping"]
    weights = [3. if any(a < end and b > start for start, end in task.critical_spans) else 1. for a, b in offsets]
    # Zero-length offsets (some special-token backends) still get weight 1.
    weights = [weight if b > a else 1. for weight, (a, b) in zip(weights, offsets)]
    features = CANFrameTokenizer(task.calibrator, window_size).encode_window(task.window)
    frame_labels = torch.zeros(window_size, dtype=torch.float32)
    frame_labels[:len(task.window)] = torch.from_numpy(task.window.is_attack.astype(np.float32))
    return dict(input_ids=torch.tensor(prompt + target, dtype=torch.long),
        prompt_ids=torch.tensor(prompt, dtype=torch.long), target_ids=torch.tensor(target, dtype=torch.long),
        labels=torch.tensor([-100] * len(prompt) + target, dtype=torch.long),
        attention_mask=torch.ones(len(prompt) + len(target), dtype=torch.long),
        loss_weights=torch.tensor([0.] * len(prompt) + weights, dtype=torch.float32),
        can_features={k: torch.from_numpy(v) for k, v in features.items()},
        win_labels=torch.tensor(bool(task.facts.anomalous_frame_indices), dtype=torch.float32),
        attack_type_labels=torch.tensor(list(AttackType).index(task.facts.attack_type), dtype=torch.long),
        frame_labels=frame_labels, task=task, target_offsets=offsets)


@dataclass
class _Source:
    window: object
    calibrator: OnlineVehicleCalibrator
    kind: str


class CANMultimodalDataset(Dataset):
    """Real windows plus eligible A1..A5/hard-benign twins, planned reproducibly.

    Unsupported real layouts are recorded in augmentation_failures, never
    silently relabeled. Supply layouts for real vehicles. Specialist tasks are
    sampled only when their corresponding verified twin pool exists; the
    effective task probabilities are exposed for auditing. For the full
    curriculum all twin types must be supported by the supplied windows.
    """
    def __init__(self, windows, tokenizer, calibrator=None, *, stage=2, seed=0,
                 window_size=64, construct_twins=True, layouts=None,
                 samples_per_epoch=None, task_type=None, language=None,
                 permutation_probability=.65, clock_probability=.5):
        if stage not in (1, 2, 3):
            raise ValueError("stage must be 1, 2 or 3")
        if not 1 <= window_size <= 64 or not 0 <= permutation_probability <= 1 or not 0 <= clock_probability <= 1:
            raise ValueError("invalid window size or augmentation probability")
        windows = list(windows)
        if not windows or any(not 1 <= len(w) <= window_size for w in windows):
            raise ValueError("provide nonempty windows within configured size")
        self.tokenizer, self.token_ids = tokenizer, ensure_can_special_tokens(tokenizer)
        self.stage, self.seed, self.epoch = stage, int(seed), 0
        self.window_size, self.language = window_size, language
        self.permutation_probability, self.clock_probability = permutation_probability, clock_probability
        if calibrator is None:
            calibrators = [OnlineVehicleCalibrator.uncalibrated()] * len(windows)
        elif isinstance(calibrator, OnlineVehicleCalibrator):
            calibrators = [calibrator] * len(windows)
        else:
            calibrators = list(calibrator)
            if len(calibrators) != len(windows):
                raise ValueError("one calibrator per window is required")
        self.sources, self.augmentation_failures = [], []
        engine = CounterfactualTwinEngine(seed=seed, layouts=layouts)
        benign = HardBenignTransientTwin(seed=seed, layouts=layouts)
        for index, (window, calibration) in enumerate(zip(windows, calibrators)):
            self.sources.append(_Source(window.copy(), calibration.copy(), "real"))
            if construct_twins and not window.is_attack.any():
                for kind in (*engine.attack_types, "hard_benign"):
                    try:
                        if kind == "hard_benign":
                            # A reserved-bit envelope may rule out acceleration
                            # but allow braking. Retry the opposite legal ramp,
                            # never remove calibration constraints to make it fit.
                            try:
                                twin = benign.generate(window, calibrator=calibration)
                            except ValueError:
                                twin = benign.generate(window, calibrator=calibration, acceleration=False)
                        else:
                            twin = engine.generate(window, kind, calibrator=calibration)
                    except ValueError as exc:
                        self.augmentation_failures.append(dict(source_index=index, kind=kind, reason=str(exc)))
                        continue
                    self.sources.append(_Source(twin, calibration.copy(), kind))
        pools = {kind: [i for i, source in enumerate(self.sources) if source.kind == kind] for kind in ("hard_benign", "A5")}
        probabilities = {k: 1 / 3 for k in STAGE1_TASKS} if stage == 1 else dict(TASK_PROBABILITIES)
        for key, pool in (("T5_hard_benign_transient", "hard_benign"), ("T6_stealth_masquerade", "A5")):
            if not pools[pool]:
                probabilities.pop(key, None)
        if task_type is not None:
            if task_type not in probabilities:
                raise ValueError("requested task is unavailable for stage/source pools")
            probabilities = {task_type: 1.}
        total = sum(probabilities.values())
        self.effective_task_probabilities = {k: v / total for k, v in probabilities.items()}
        size = len(self.sources) if samples_per_epoch is None else int(samples_per_epoch)
        if size < 1:
            raise ValueError("samples_per_epoch must be positive")
        rng = np.random.default_rng(seed)
        self.plan, self.strata = [], []
        keys, p = list(self.effective_task_probabilities), list(self.effective_task_probabilities.values())
        order = np.arange(len(self.sources))
        for index in range(size):
            if index % len(self.sources) == 0 and size != len(self.sources):
                order = rng.permutation(len(self.sources))
            task = str(rng.choice(keys, p=p))
            source_index = int(order[index % len(self.sources)])
            if task == "T5_hard_benign_transient":
                source_index = int(rng.choice(pools["hard_benign"]))
            elif task == "T6_stealth_masquerade":
                source_index = int(rng.choice(pools["A5"]))
            source = self.sources[source_index]
            types = source.window.attack_types[source.window.is_attack].astype(int)
            label = int(np.bincount(types, minlength=6).argmax()) if len(types) else 0
            self.plan.append((source_index, task))
            self.strata.append((label, source.kind == "hard_benign"))
        self.window_labels = [label != 0 for label, _ in self.strata]

    def __len__(self):
        return len(self.plan)

    def set_epoch(self, epoch):
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        self.epoch = int(epoch)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        source_index, task_type = self.plan[index]
        source = self.sources[source_index]
        w, cal = source.window, source.calibrator
        # T7 performs its mandatory transformations in the factory, once only.
        if task_type != "T7_unseen_vehicle_audit":
            w, cal, _ = SyncedIDPermutation(self.permutation_probability, seed=int(rng.integers(2**32))).apply(w, cal)
            w, cal, _ = ClockRateScaling(self.clock_probability, seed=int(rng.integers(2**32))).apply(w, cal)
        factory = MultimodalTaskFactory(self.window_size, seed=int(rng.integers(2**32)))
        task = factory.create(w, cal, task_type=task_type, stage=self.stage, language=self.language, sample_kind=source.kind)
        return encode_task(task, self.tokenizer, window_size=self.window_size, token_ids=self.token_ids)


class StratifiedCANBatchSampler(Sampler):
    """Full balanced batches, sampling with replacement in minority strata.

    Each batch has 30..40% benign; attack types and ordinary/hard benign pools
    are cycled evenly. Iterative proportional fitting preserves curriculum
    task marginals when the dataset has enough task/class combinations. For
    sparse/impossible combinations, class balance takes priority and
    task_mix_preserved is False; no unsupported sample is fabricated.
    """
    def __init__(self, dataset, batch_size, *, num_batches=None, seed=0, benign_fraction=.35):
        if not .3 <= benign_fraction <= .4 or batch_size < 3:
            raise ValueError("need batch_size >=3 and benign_fraction in [.3,.4]")
        lower, upper = math.ceil(.3 * batch_size), math.floor(.4 * batch_size)
        if lower > upper:
            raise ValueError("batch size cannot represent a 30..40% benign share")
        self.benign_count = min(upper, max(lower, round(batch_size * benign_fraction)))
        self.batch_size, self.seed, self.epoch = int(batch_size), int(seed), 0
        self.num_batches = math.ceil(len(dataset) / batch_size) if num_batches is None else int(num_batches)
        if self.num_batches < 1:
            raise ValueError("num_batches must be positive")
        self.benign, self.attack = {}, {}
        for i, (label, hard) in enumerate(dataset.strata):
            pool = self.benign if label == 0 else self.attack
            pool.setdefault(hard if label == 0 else label, []).append(i)
        if not self.benign or not self.attack:
            raise ValueError("balanced batches require both benign and attack samples")
        self.task_pools, self.task_weights = {}, {}
        self.task_mix_preserved = False
        row_keys = [(0, k) for k in self.benign] + [(1, k) for k in self.attack]
        tasks = list(dataset.effective_task_probabilities)
        desired_tasks = np.array([dataset.effective_task_probabilities[t] for t in tasks])
        fraction = self.benign_count / self.batch_size
        desired_rows = np.array([fraction / len(self.benign) if group == 0 else (1 - fraction) / len(self.attack) for group, _ in row_keys])
        joint = np.zeros((len(row_keys), len(tasks)))
        for row, (group, key) in enumerate(row_keys):
            indices = (self.benign if group == 0 else self.attack)[key]
            pool = {task: [] for task in tasks}
            for index in indices:
                pool[dataset.plan[index][1]].append(index)
            self.task_pools[group, key] = pool
            joint[row] = [bool(pool[task]) for task in tasks]
        if (joint.sum(0) > 0).all():
            for _ in range(1000):
                joint *= (desired_rows / np.maximum(joint.sum(1), 1e-100))[:, None]
                joint *= desired_tasks / np.maximum(joint.sum(0), 1e-100)
                if np.max(np.abs(joint.sum(1) - desired_rows)) < 1e-8:
                    self.task_mix_preserved = True
                    break
            if self.task_mix_preserved:
                for row, key in enumerate(row_keys):
                    self.task_weights[key] = joint[row] / joint[row].sum()
        self._tasks = tasks

    def __len__(self):
        return self.num_batches

    def set_epoch(self, epoch):
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        self.epoch = int(epoch)

    def __iter__(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
        normal_keys, attack_keys = list(self.benign), list(self.attack)
        rng.shuffle(normal_keys)
        rng.shuffle(attack_keys)
        cursors = [0, 0]
        for _ in range(self.num_batches):
            batch = []
            for group, keys, count, cursor in ((self.benign, normal_keys, self.benign_count, 0),
                    (self.attack, attack_keys, self.batch_size - self.benign_count, 1)):
                for _ in range(count):
                    key = keys[cursors[cursor] % len(keys)]
                    pool = group[key]
                    if self.task_mix_preserved:
                        task = str(rng.choice(self._tasks, p=self.task_weights[cursor, key]))
                        pool = self.task_pools[cursor, key][task]
                    batch.append(int(rng.choice(pool)))
                    cursors[cursor] += 1
            rng.shuffle(batch)
            yield batch


class CANMultimodalCollator:
    def __init__(self, tokenizer, *, inference_mode=False):
        if tokenizer.pad_token_id is None:
            raise ValueError("set a pad_token_id before batching")
        self.pad_token_id, self.inference_mode = int(tokenizer.pad_token_id), bool(inference_mode)

    def __call__(self, samples):
        if not samples:
            raise ValueError("cannot collate an empty batch")
        sequences = [s["prompt_ids" if self.inference_mode else "input_ids"] for s in samples]
        size, length = len(samples), max(map(len, sequences))
        batch = dict(input_ids=torch.full((size, length), self.pad_token_id, dtype=torch.long),
            attention_mask=torch.zeros((size, length), dtype=torch.long))
        if not self.inference_mode:
            batch.update(labels=torch.full((size, length), -100, dtype=torch.long),
                         loss_weights=torch.zeros((size, length), dtype=torch.float32))
        for i, (sequence, sample) in enumerate(zip(sequences, samples)):
            start = length - len(sequence) if self.inference_mode else 0
            span = slice(start, start + len(sequence))
            batch["input_ids"][i, span] = sequence
            batch["attention_mask"][i, span] = 1
            if not self.inference_mode:
                batch["labels"][i, span] = sample["labels"]
                batch["loss_weights"][i, span] = sample["loss_weights"]
        positions = (batch["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        batch["position_ids"] = positions.unsqueeze(0).expand(3, size, length).contiguous()
        for key in samples[0]["can_features"]:
            batch[key] = torch.stack([s["can_features"][key] for s in samples])
        for key in ("win_labels", "attack_type_labels", "frame_labels"):
            batch[key] = torch.stack([s[key] for s in samples])
        for key, tensor in batch.items():
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                raise ValueError(f"non-finite collated tensor: {key}")
        return batch
