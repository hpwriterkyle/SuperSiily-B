"""WP2 acceptance: measured teacher evidence and leakage-free trainable batches.

Bias/loss tests exercise the architecture's mathematical contract locally;
the production bridge and training losses are outside WP2's allowed files.
"""
from dataclasses import replace
import json
import re
from collections import Counter

import numpy as np
import pytest
import torch
import torch.nn.functional as TF
from torch.utils.data import DataLoader

from can_llm_ids.schema import CANFrame, CANWindow, AttackType, AlertOutput, SignalSpec, DBCMessageSpec
from can_llm_ids.data.parsers import generate_realistic_vehicle_session, payload_checksum
from can_llm_ids.data.splitter import extract_sliding_windows, split_session_chronologically
from can_llm_ids.data.augmentations import CounterfactualTwinEngine, HardBenignTransientTwin, SyncedIDPermutation, ClockRateScaling
from can_llm_ids.features.calibrator import OnlineVehicleCalibrator, IDStatistics
from can_llm_ids.features.tokenizer import CANFrameTokenizer, FEATURE_INDEX as F
from can_llm_ids.explainer import GroundTruthExplainer, MultimodalTaskFactory, synthesize_dbc_for_window
from can_llm_ids.explainer.task_factory import STAGE1_TASKS, TASK_PROBABILITIES, JSON_TASKS, TEMPLATES
from can_llm_ids.data.dataset import (SPECIAL_CAN_TOKENS, ensure_can_special_tokens, build_offline_tokenizer,
    encode_task, CANMultimodalDataset, StratifiedCANBatchSampler, CANMultimodalCollator)


@pytest.fixture(scope="module")
def corpus():
    session = generate_realistic_vehicle_session("Soul", 8, seed=0, jitter_std=0.)
    cal = OnlineVehicleCalibrator().fit(session)
    window = next(extract_sliding_windows(session[1000:], source_offset=1000))
    window.dbc_messages = synthesize_dbc_for_window(window)
    twins = CounterfactualTwinEngine(seed=73).generate_all(window, calibrator=cal)
    twins["hard_benign"] = HardBenignTransientTwin(seed=42)(window, calibrator=cal)
    return session, cal, window, twins


@pytest.fixture(scope="module")
def tokenizer():
    return build_offline_tokenizer()


def make_task(corpus, task, language="zh", seed=0):
    _, cal, window, twins = corpus
    kind = "hard_benign" if task.startswith("T5") else "A5" if task.startswith("T6") else "A1"
    return MultimodalTaskFactory(seed=seed).create(twins[kind], cal, task_type=task,
        stage=1 if task in STAGE1_TASKS else 2, language=language, sample_kind=kind)


def check_truth(task):
    alert = AlertOutput.from_llm_output(task.assistant_target)
    w = task.window
    assert alert.anomalous_frame_indices == np.flatnonzero(w.is_attack).tolist()
    assert alert.target_can_ids == [f"0x{x:03X}" for x in sorted(set(w.arbitration_ids[w.is_attack]))]
    assert alert.alert == bool(w.is_attack.any())
    expected = int(np.bincount(w.attack_types[w.is_attack], minlength=6).argmax()) if w.is_attack.any() else 0
    assert alert.attack_type == list(AttackType)[expected]
    return alert


@pytest.mark.parametrize("language", ["zh", "en"])
@pytest.mark.parametrize("task_type", [*STAGE1_TASKS, *TASK_PROBABILITIES])
def test_all_eleven_tasks_bilingual_and_grounded(corpus, task_type, language):
    task = make_task(corpus, task_type, language)
    assert len(set(TEMPLATES[task_type])) >= 6
    assert task.user_prompt.count("<|can_cls|>") == 1
    assert task.user_prompt.count("<|can_frame|>") == 64
    assert task.prompt_prefix.endswith("<|im_start|>assistant\n")
    if task_type in JSON_TASKS:
        alert = check_truth(task)
        if task_type.startswith("T5"):
            assert not alert.alert
            assert 'checksum_verified_count' in alert.forensic_summary
        if task_type.startswith("T6"):
            assert alert.attack_type == AttackType.MASQUERADE
            assert ("周期未见异常" if language == "zh" else "timing is normal") in alert.forensic_summary
        if task_type.startswith("T8"):
            assert "\n" not in task.assistant_target and len(alert.forensic_summary) <= 6
    if task_type.startswith("T3"):
        assert "Static DBC" in task.user_prompt
        assert "SyntheticSensor" in task.assistant_target and "raw_count" in task.assistant_target
    if task_type in ("S1_C", "T4_frame_pointer_forensics"):
        for i in task.metadata["pointer_indices"]:
            assert f"#{i:02d}" in task.assistant_target
            assert f"0x{task.window.arbitration_ids[i]:03X}" in task.assistant_target


@pytest.mark.parametrize("language", ["zh", "en"])
@pytest.mark.parametrize("task_type", [*STAGE1_TASKS, *TASK_PROBABILITIES])
def test_dense_unique_id_targets_are_bounded_and_truth_exact(tokenizer, task_type, language):
    fuzzy = CANWindow.from_frames([CANFrame(i * .001, 0x100 + i, 8,
        bytes((i * 17 + b * 31) % 256 for b in range(8)),
        is_attack=True, attack_type=AttackType.FUZZY) for i in range(64)])
    window, kind = fuzzy, "real"
    # Preserve specialist eligibility: T5 is benign and T6 is masquerade, never Fuzzy.
    if task_type.startswith(("T5", "T6")):
        kind = "hard_benign" if task_type.startswith("T5") else "A5"
        with pytest.raises(ValueError):
            MultimodalTaskFactory().create(fuzzy, task_type=task_type, sample_kind=kind)
        window = fuzzy.copy()
        window.is_attack[:] = kind == "A5"
        window.attack_types[:] = 5 if kind == "A5" else 0
    task = MultimodalTaskFactory(seed=7).create(window, task_type=task_type,
        stage=1 if task_type in STAGE1_TASKS else 2, language=language,
        template_index=0 if language == "zh" else 6, sample_kind=kind)
    # This is a target-text budget, not a cap on the separate static DBC prompt.
    # Four UTF-8 bytes/token is only a BPE-equivalent estimate, not a tokenizer guarantee.
    target_bytes = len(task.assistant_target.encode("utf-8"))
    assert target_bytes < 3200, (task_type, language, target_bytes)
    assert target_bytes / 4 < 900
    sample = encode_task(task, tokenizer)
    assert tokenizer.decode(sample["target_ids"].tolist()) == task.assistant_target + "<|im_end|>\n"
    assert sample["frame_labels"].sum() == (0 if kind == "hard_benign" else 64)
    if task_type in JSON_TASKS:
        alert = check_truth(task)
        assert len(alert.anomalous_frame_indices) == len(alert.target_can_ids) == (0 if kind == "hard_benign" else 64)
        if kind != "hard_benign" and not task_type.startswith("T8"):
            assert '"total_anomalous_frames":64' in alert.forensic_summary
    if task_type == "S1_A":
        communication = json.loads(task.assistant_target.splitlines()[1])
        assert communication["active_can_id_count"] == 64
        assert communication["active_can_ids"] == task.facts.active_can_ids[:8]
        assert list(communication["periods"]) == task.facts.dominant_can_ids[:4]
    # Dense labels may affect the answer, but never the instruction/DBC prompt.
    if kind == "real":
        normal = fuzzy.copy()
        normal.is_attack[:] = False
        normal.attack_types[:] = 0
        other = MultimodalTaskFactory(seed=7).create(normal, task_type=task_type,
            stage=1 if task_type in STAGE1_TASKS else 2,
            language=language, template_index=0 if language == "zh" else 6)
        assert task.user_prompt == other.user_prompt


def test_dbc_target_bounds_signal_details_without_truncating_teacher_facts():
    window = CANWindow.from_frames([CANFrame(i * .01, 0x123, 8, b"\xff" * 8,
        is_attack=True, attack_type=AttackType.FUZZY) for i in range(64)])
    window.dbc_messages = {0x123: DBCMessageSpec(0x123, "KnownECU", 8,
        [SignalSpec("SyntheticSensor" if i == 0 else f"Aux{i}", i * 6, 6,
                    unit="raw_count", maximum=1.) for i in range(10)])}
    task = MultimodalTaskFactory().create(window, task_type="T3_dbc_grounded_explain",
                                          language="en", template_index=6)
    rendered = json.loads(task.assistant_target.splitlines()[1])
    assert len(rendered) == 8 and len(task.facts.dbc_signals) == 10
    assert "SyntheticSensor" in task.assistant_target and "raw_count" in task.assistant_target
    for view, facts in zip(rendered, task.facts.dbc_signals):
        for key in ("sample_indices", "out_of_range_indices"):
            assert view[key] == list(range(8))
            assert facts[key] == list(range(64))


@pytest.mark.parametrize("stage", [2, 3])
def test_stage_curricula_probabilities_and_epoch_reproducibility(corpus, tokenizer, stage):
    _, cal, window, twins = corpus
    ds = CANMultimodalDataset([window, twins["A3"]], tokenizer, cal, stage=stage, samples_per_epoch=6000, seed=11)
    assert ds.effective_task_probabilities == TASK_PROBABILITIES
    counts = Counter(task for _, task in ds.plan)
    for task, probability in TASK_PROBABILITIES.items():
        assert abs(counts[task] / len(ds) - probability) < .025
    assert not ds.augmentation_failures
    assert {s.kind for s in ds.sources} >= {"real", "A1", "A2", "A3", "A4", "A5", "hard_benign"}
    assert torch.equal(ds[7]["input_ids"], ds[7]["input_ids"])
    before = ds[7]["can_features"]["timestamps"].clone()
    ds.set_epoch(1)
    assert not torch.equal(before, ds[7]["can_features"]["timestamps"])
    assert cal.to_json() == corpus[1].to_json()


def test_two_thousand_five_hundred_prompts_have_no_shortcuts(corpus):
    factory = MultimodalTaskFactory(seed=11)
    _, cal, window, twins = corpus
    counts, languages, templates = Counter(), Counter(), {}
    for i in range(2500):
        task = [*STAGE1_TASKS, *TASK_PROBABILITIES][i % 11]
        kind = "hard_benign" if task.startswith("T5") else "A5" if task.startswith("T6") else ["A1", "A2", "A3", "A4", "A5", "hard_benign"][i % 6]
        item = factory.create(twins[kind], cal, task_type=task, stage=1 if task.startswith("S1") else 2, sample_kind=kind)
        prompt = item.user_prompt
        counts[task] += 1
        languages[item.language] += 1
        templates.setdefault(task, set()).add(item.metadata["template_index"])
        assert prompt.count("<|can_cls|>") == 1 and prompt.count("<|can_frame|>") == 64
        assert not re.search(r"(?i)(?<![\w])(?:[0-9a-f]{2}[ \t]+){7}[0-9a-f]{2}(?![\w])", prompt)
        assert not re.search(r"\d+\.\d{3,}\s*[,; ]\s*\d+\.\d{3,}", prompt)
        for frame in item.window:
            assert frame.data.hex(" ").upper() not in prompt.upper() if len(frame.data) == 8 else True
            assert f"{frame.timestamp:.9f}" not in prompt
        assert item.task_type not in prompt
        if task != "T3_dbc_grounded_explain":
            assert not re.search(r"\b0x[\dA-Fa-f]+", prompt)
        if task in JSON_TASKS:
            check_truth(item)
    assert len(counts) == 11 and all(len(v) == 8 for v in templates.values())
    assert .77 < languages["zh"] / 2500 < .83


def test_specialist_prompts_do_not_encode_the_answer(corpus):
    _, cal, w, twins = corpus
    prompts = []
    for task, window, kind in (("T1_detect_localize_json", w, "real"),
            ("T5_hard_benign_transient", twins["hard_benign"], "hard_benign"),
            ("T6_stealth_masquerade", twins["A5"], "A5")):
        prompts.append(MultimodalTaskFactory().create(window, cal, task_type=task,
            language="zh", template_index=0, sample_kind=kind).user_prompt)
    assert len(set(prompts)) == 1


@pytest.mark.parametrize("task_type", [*STAGE1_TASKS, *TASK_PROBABILITIES])
@pytest.mark.parametrize("language", ["zh", "en"])
def test_independent_encoding_and_exact_weight_spans(corpus, tokenizer, task_type, language):
    task = make_task(corpus, task_type, language)
    sample = encode_task(task, tokenizer)
    n = len(sample["prompt_ids"])
    assert sample["input_ids"][:n].tolist() == tokenizer.encode(task.prompt_prefix, add_special_tokens=False)
    assert sample["input_ids"][n:].tolist() == tokenizer.encode(task.assistant_target + "<|im_end|>\n", add_special_tokens=False)
    assert (sample["labels"][:n] == -100).all() and (sample["loss_weights"][:n] == 0).all()
    assert torch.equal(sample["labels"][n:], sample["target_ids"])
    # Independent reference regex checks entire key/value ranges, including lists.
    spans = [m.span() for m in re.finditer(r'"(?:alert|attack_type|anomalous_frame_indices|target_can_ids)"\s*:\s*(?:true|false|"[^"\\]*"|\[[^\]]*\])', task.assistant_target)]
    if task_type in ("S1_C", "T4_frame_pointer_forensics"):
        spans += [m.span() for m in re.finditer(r"#\d{2}\b|\b0x[0-9A-F]+\b", task.assistant_target)]
    for index, (a, b) in enumerate(sample["target_offsets"]):
        expected = 3. if b > a and any(a < end and b > start for start, end in spans) else 1.
        assert sample["loss_weights"][n + index].item() == expected
    assert (sample["loss_weights"][n:] == 1).any()
    if spans:
        assert (sample["loss_weights"][n:] == 3).any()
    eos_positions = sample["input_ids"] == tokenizer.eos_token_id
    assert (sample["loss_weights"][n:][eos_positions[n:]] == 1).all()
    for token_id in ensure_can_special_tokens(tokenizer).values():
        assert (sample["labels"][sample["input_ids"] == token_id] == -100).all()


def test_token_registration_chatml_roundtrip(tokenizer):
    before = len(tokenizer)
    ids = ensure_can_special_tokens(tokenizer)
    assert len(tokenizer) == before and len(set(ids.values())) == 4
    assert tokenizer.encode("".join(SPECIAL_CAN_TOKENS), add_special_tokens=False) == list(ids.values())
    text = "中文 #05 0x18FF1234\nEnglish"
    assert tokenizer.decode(tokenizer.encode(text, add_special_tokens=False)) == text
    assert tokenizer.encode("<|im_start|>", add_special_tokens=False) == [tokenizer.convert_tokens_to_ids("<|im_start|>")]
    chat = tokenizer.apply_chat_template([dict(role="user", content="test")], tokenize=False, add_generation_prompt=True)
    assert chat.endswith("<|im_start|>assistant\n")


@pytest.mark.parametrize("inference", [False, True])
def test_collator_padding_positions_all_feature_shapes(corpus, tokenizer, inference):
    samples = [encode_task(make_task(corpus, task), tokenizer) for task in ("S1_A", "T3_dbc_grounded_explain", "T8_fast_soc_alert")]
    batch = CANMultimodalCollator(tokenizer, inference_mode=inference)(samples)
    length = batch["input_ids"].shape[1]
    assert batch["position_ids"].shape == (3, 3, length)
    for i, s in enumerate(samples):
        seq = s["prompt_ids" if inference else "input_ids"]
        mask = batch["attention_mask"][i].bool()
        assert torch.equal(batch["input_ids"][i, mask], seq)
        assert (batch["input_ids"][i, ~mask] == tokenizer.pad_token_id).all()
        assert torch.equal(batch["position_ids"][0, i, mask], torch.arange(len(seq)))
        assert torch.equal(mask, torch.arange(length) >= length - len(seq) if inference else torch.arange(length) < len(seq))
        if not inference:
            assert (batch["labels"][i, ~mask] == -100).all()
            assert (batch["loss_weights"][i, ~mask] == 0).all()
        for key in s["can_features"]:
            assert torch.equal(batch[key][i], s["can_features"][key])
    assert torch.equal(batch["position_ids"][0], batch["position_ids"][2])
    assert batch["win_labels"].shape == (3,) and batch["win_labels"].dtype == torch.float32
    assert batch["attack_type_labels"].shape == (3,) and batch["attack_type_labels"].dtype == torch.long
    assert batch["frame_labels"].shape == (3, 64)
    assert batch["id_nibbles"].shape == (3, 64, 8) and batch["payload_bits"].shape == (3, 64, 64)
    assert batch["frame_mask"].dtype == torch.bool
    assert all(torch.isfinite(v).all() for v in batch.values())
    if inference:
        assert "labels" not in batch and "loss_weights" not in batch


def test_extreme_numeric_attention_and_weighted_causal_loss(tokenizer):
    frames = [CANFrame([0., 0., -.002, .01][i % 4], 0x123 if i < 63 else 0x18FF1234,
                       [0, 3, 8, 8][i % 4], bytes([0, 3, 8, 8][i % 4]), is_extended_id=i == 63) for i in range(64)]
    w = CANWindow.from_frames(frames)
    cal = OnlineVehicleCalibrator.uncalibrated()
    cal.stats[0x123] = IDStatistics(mean_dt=.01, std_dt=0., count=50)
    task = MultimodalTaskFactory().create(w, cal, task_type="T8_fast_soc_alert")
    sample = encode_task(task, tokenizer)
    batch = CANMultimodalCollator(tokenizer)([sample])
    assert all(torch.isfinite(v).all() for v in batch.values())
    t = batch["timestamps"]
    log_dt = torch.log10((t[:, :, None] - t[:, None, :]).abs() + 1e-5)
    centers = torch.linspace(-5, 1, 16)
    rbf = torch.exp(-((log_dt[..., None] - centers) ** 2))
    equal = batch["raw_can_ids"][:, :, None] == batch["raw_can_ids"][:, None, :]
    bias = rbf.sum(-1) + equal.float()
    attention = torch.softmax(bias.to(torch.bfloat16).float(), -1)
    assert torch.isfinite(attention).all()
    logits = torch.randn(1, batch["input_ids"].shape[1], len(tokenizer), requires_grad=True)
    weights = batch["loss_weights"][:, 1:]
    loss = TF.cross_entropy(logits[:, :-1].reshape(-1, len(tokenizer)), batch["labels"][:, 1:].reshape(-1), reduction="none").view_as(weights)
    lm = (loss * weights).sum() / weights.sum().clamp_min(1)
    win = torch.zeros(1, requires_grad=True)
    frame = torch.zeros(1, 64, requires_grad=True)
    total = lm + TF.binary_cross_entropy_with_logits(win, batch["win_labels"]) + (TF.binary_cross_entropy_with_logits(frame, batch["frame_labels"], reduction="none") * batch["frame_mask"]).mean()
    total.backward()
    assert torch.isfinite(total) and torch.isfinite(logits.grad).all()
    assert logits.grad[:, :len(sample["prompt_ids"]) - 1].abs().sum() == 0
    assert logits.grad[:, len(sample["prompt_ids"]) - 1:].abs().sum() > 0
    for i, f in enumerate(frames):
        assert (batch["payload_bytes"][0, i, f.dlc:] == 256).all()
        assert (batch["payload_bits"][0, i, f.dlc * 8:] == 0).all()
    isolated = batch["cont_feats"][0, 63]
    assert isolated[F["has_prev_same_id"]] == isolated[F["r_id"]] == isolated[F["z_id"]] == 0


def test_sampler_balances_95_percent_normal_and_attack_types(corpus, tokenizer):
    _, cal, window, twins = corpus
    ds = CANMultimodalDataset([window] * 95 + [twins[f"A{i}"] for i in range(1, 6)], tokenizer,
        cal, construct_twins=False, task_type="T1_detect_localize_json")
    assert sum(ds.window_labels) == 5
    sampler = StratifiedCANBatchSampler(ds, 20, num_batches=30, seed=8)
    types = Counter()
    for indices in sampler:
        assert len(indices) == 20
        labels = [ds.strata[i][0] for i in indices]
        assert .30 <= labels.count(0) / 20 <= .40
        types.update(x for x in labels if x)
    assert max(types.values()) - min(types.values()) <= 1 and len(types) == 5
    before = list(sampler)
    assert before == list(sampler)
    sampler.set_epoch(1)
    assert before != list(sampler)
    batch = next(iter(DataLoader(ds, batch_sampler=StratifiedCANBatchSampler(ds, 10, num_batches=1), collate_fn=CANMultimodalCollator(tokenizer))))
    assert .6 <= batch["win_labels"].mean() <= .7


@pytest.mark.parametrize("attack", ["A1", "A2", "A3", "A4", "A5"])
def test_permutation_is_exactly_synchronized(corpus, tokenizer, attack):
    _, cal, _, twins = corpus
    w = twins[attack]
    out, remapped, mapping = SyncedIDPermutation(seed=10).apply(w, cal, force=True)
    old = CANFrameTokenizer(cal)(w)
    new = CANFrameTokenizer(remapped)(out)
    np.testing.assert_array_equal(old["cont_feats"][:, [F["r_id"], F["z_id"]]], new["cont_feats"][:, [F["r_id"], F["z_id"]]])
    np.testing.assert_array_equal(old["raw_can_ids"][:, None] == old["raw_can_ids"], new["raw_can_ids"][:, None] == new["raw_can_ids"])
    decoded = (new["id_nibbles"] << np.arange(28, -1, -4)).sum(-1)
    np.testing.assert_array_equal(decoded, out.arbitration_ids)
    task = MultimodalTaskFactory().create(out, remapped)
    alert = check_truth(task)
    assert set(map(lambda x: int(x, 16), alert.target_can_ids)) == set(decoded[out.is_attack])
    assert set(out.dbc_messages) == {mapping[k] for k in w.dbc_messages}
    for key in re.findall(r"\b0x[0-9A-F]+\b", task.assistant_target):
        assert int(key, 16) in set(decoded)


def test_forensics_measurements_phase_split_replay_stealth_and_fuzz(corpus):
    _, cal, w, twins = corpus
    explain = GroundTruthExplainer()
    f = explain(w, cal)
    assert f.duration_ms == pytest.approx((w.timestamps.max() - w.timestamps.min()) * 1000)
    assert f.frame_rate_hz == pytest.approx(len(w) / (f.duration_ms / 1000))
    assert f.bus_load_pct == pytest.approx(len(w) * (47 + 64) / 500000 / (f.duration_ms / 1000) * 100)
    assert f.dominant_can_ids[0] == max(f.id_statistics, key=lambda k: f.id_statistics[k]["count"])
    for attack, twin in twins.items():
        graph = explain(twin, cal)
        json.loads(graph.to_json())
        evidence = [graph.frame_facts[i] for i in graph.anomalous_frame_indices]
        if attack == "A1":
            assert any(x["phase_split"] for x in evidence)
            assert any(x["deviation_pct"] < 0 for x in evidence)
        if attack == "A4":
            assert any(x["counter_breaks"] for x in evidence)
        if attack == "A5":
            assert all(x["stealth_timing"] for x in evidence)
            assert any(x["signal_jumps"] or x["constant_bit_flips"] for x in evidence)
        if attack == "A3":
            assert any(x["constant_bit_flips"] or x["high_entropy_payload"] for x in evidence)
        if attack == "hard_benign":
            assert not evidence
            assert graph.uds_sessions and graph.uds_sessions[0]["sid"] == 0x22
            ecu_facts = [x for x in graph.frame_facts if int(x["can_id"], 16) not in (0x7DF, 0x7E8)]
            assert not any(x["counter_breaks"] for x in ecu_facts)
            assert all(x["checksum_valid"] is True for x in ecu_facts if sum(twin.arbitration_ids == int(x["can_id"], 16)) >= 4)


@pytest.mark.parametrize("checksum", ["xor", "crc8"])
@pytest.mark.parametrize("modulus,shift", [(16, 0), (16, 4), (256, 0)])
def test_roles_counters_checksum_and_curves(checksum, modulus, shift):
    frames = []
    for i in range(64):
        data = bytearray((1000 + i * 7).to_bytes(2, "little") + bytes([i // 24, 0, 0xAA, 0x55, ((i + 250) % modulus) << shift]))
        data.append(payload_checksum(data, checksum))
        frames.append(CANFrame(i * .01, 0x123, 8, data))
    w = CANWindow.from_frames(frames)
    f = GroundTruthExplainer()(w)
    roles = f.id_statistics["0x123"]["roles"]
    assert any(x["role"] == "rolling_counter" and x["byte_start"] == 6 and x["modulus"] == modulus and x["shift"] == shift for x in roles)
    assert any(x.get("checksum_kind") == checksum for x in roles)
    assert any(x["role"] == "continuous_sensor" and x["byte_start"] == 0 and x["byte_end"] == 1 and x["trend"] == "rising" for x in roles)
    assert any(x["role"] == "discrete_flag" and x["byte_start"] == 2 for x in roles)
    assert any(x["role"] == "constant_padding" for x in roles)


@pytest.mark.parametrize("sid,selector", [(1, b"\x0c"), (0x10, b"\x03"), (0x22, b"\xf1\x86")])
def test_uds_requires_matching_positive_service_selector_and_address(sid, selector):
    def payload(service, key):
        body = bytes([service]) + key
        return bytes([len(body)]) + body + bytes(7 - len(body))
    w = CANWindow.from_frames([CANFrame(0, 0x7E0, 8, payload(sid, selector)),
        CANFrame(.01, 0x7E9, 8, payload(sid + 0x40, selector)),
        CANFrame(.02, 0x7E8, 8, payload(sid + 0x40, bytes(len(selector)))),
        CANFrame(.03, 0x7E8, 8, payload(sid + 0x40, selector))])
    sessions = GroundTruthExplainer()(w).uds_sessions
    assert len(sessions) == 1 and sessions[0]["response_index"] == 3


def test_dbc_physical_values_signed_motorola_short_rtr_and_bounds():
    w = CANWindow.from_frames([CANFrame(0, 0x123, 4, bytes.fromhex("01 00 01 00")),
        CANFrame(.1, 0x123, 4, bytes.fromhex("03 00 03 00")),
        CANFrame(.2, 0x123, 1, b"\x02"), CANFrame(.3, 0x123, 8, b"", is_remote_frame=True)])
    w.dbc_messages = {0x123: DBCMessageSpec(0x123, "KnownECU", 4, [
        SignalSpec("Speed", 0, 16, scale=.5, offset=-1, unit="km/h", maximum=0.),
        SignalSpec("Angle", 23, 16, "big_endian", True, .25, -2., "deg")])}
    facts = GroundTruthExplainer()(w).dbc_signals
    speed = facts[0]
    assert speed["start"] == -.5 and speed["end"] == .5
    assert speed["minimum"] == -.5 and speed["maximum"] == .5 and speed["max_abs_rate"] == 10.
    assert speed["out_of_range_indices"] == [1] and speed["sample_indices"] == [0, 1]
    assert facts[1]["start"] == 62. and facts[1]["end"] == 190.


def test_t7_forces_transforms_and_mixes_cold_calibrated(corpus):
    _, cal, w, _ = corpus
    seen = set()
    snapshot = cal.to_json()
    for seed in range(40):
        task = MultimodalTaskFactory(seed=seed).create(w, cal, task_type="T7_unseen_vehicle_audit")
        seen.add(task.calibrator.mode)
        assert task.metadata["clock_factor"] != 1
        assert any(k != v for k, v in task.metadata["id_mapping"].items())
        if task.calibrator.mode == "uncalibrated_cold_start":
            assert not task.window.prev_ts_by_id and not task.calibrator.stats
            assert all(x["period_state"] in ("first_occurrence", "baseline_unavailable") for x in task.facts.frame_facts)
        check_truth(task)
    assert seen == {"calibrated", "uncalibrated_cold_start"}
    assert cal.to_json() == snapshot


def test_teacher_labels_do_not_change_protocol_features_or_calibration(corpus, tokenizer):
    _, cal, _, twins = corpus
    a = twins["A5"]
    b = a.copy()
    b.is_attack[:] = False
    b.attack_types[:] = 0
    snapshot = cal.to_json()
    first, second = CANFrameTokenizer(cal)(a), CANFrameTokenizer(cal)(b)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    fa, fb = GroundTruthExplainer()(a, cal), GroundTruthExplainer()(b, cal)
    assert fa.id_statistics == fb.id_statistics and fa.dbc_signals == fb.dbc_signals
    for x, y in zip(fa.frame_facts, fb.frame_facts):
        assert {k: v for k, v in x.items() if k not in ("is_attack", "stealth_timing", "legal_phase_brackets")} == {k: v for k, v in y.items() if k not in ("is_attack", "stealth_timing", "legal_phase_brackets")}
    CANMultimodalDataset([a, b], tokenizer, cal, construct_twins=False)[0]
    b.timestamps += 50
    b.payload[:] = 255
    GroundTruthExplainer()(b, cal)
    assert cal.to_json() == snapshot


def test_split_guard_before_windowing_and_calibrator_prefix_no_future(corpus):
    session, _, _, _ = corpus
    raw = CANWindow.from_frames(session)
    parts = split_session_chronologically(raw)
    windows = {k: list(extract_sliding_windows(v, stride=17)) for k, v in parts.items()}
    covered = {k: set(np.concatenate([w.source_indices for w in seq])) for k, seq in windows.items()}
    for a, b in (("train", "val"), ("val", "test"), ("train", "test")):
        assert not covered[a] & covered[b]
        assert min(covered[b]) - max(covered[a]) > 64
    original = OnlineVehicleCalibrator().fit(session).to_json()
    altered = [replace(f, data=bytes([255]) * f.dlc, is_attack=True, attack_type=AttackType.FUZZY) if f.timestamp >= session[0].timestamp + 5 else f for f in session]
    assert OnlineVehicleCalibrator().fit(altered).to_json() == original


def test_partial_empty_zero_duration_and_unavailable_tasks(corpus, tokenizer):
    empty = GroundTruthExplainer()(CANWindow.from_frames([]))
    assert empty.num_frames == 0 and empty.frame_rate_hz is None and empty.bus_load_pct is None
    w = CANWindow.from_frames([CANFrame(0, 0x123, 0, b"")])
    task = MultimodalTaskFactory().create(w, task_type="S1_C", stage=1)
    sample = encode_task(task, tokenizer)
    assert sample["can_features"]["frame_mask"].sum() == 1
    assert task.metadata["pointer_indices"] == [0]
    ds = CANMultimodalDataset([w], tokenizer, samples_per_epoch=3)
    assert ds.augmentation_failures and "T5_hard_benign_transient" not in ds.effective_task_probabilities
    with pytest.raises(ValueError, match="both benign and attack"):
        StratifiedCANBatchSampler(ds, 10)
    with pytest.raises(ValueError):
        MultimodalTaskFactory().create(w, task_type="T5_hard_benign_transient")
    with pytest.raises(ValueError):
        CANMultimodalDataset([w], tokenizer, stage=0)
    with pytest.raises(ValueError):
        CANMultimodalCollator(tokenizer)([])


def test_pointer_order_not_label_order(corpus):
    orders = set()
    for seed in range(40):
        task = make_task(corpus, "T4_frame_pointer_forensics", seed=seed)
        pointers = task.metadata["pointer_indices"]
        assert len(pointers) == 2
        assert task.window.arbitration_ids[pointers[0]] == task.window.arbitration_ids[pointers[1]]
        orders.add(tuple(task.window.is_attack[pointers].tolist()))
    assert orders == {(True, False), (False, True)}


@pytest.mark.parametrize("values,trend", [
    ([10, 13, 16, 19, 22, 25], "rising"),
    ([25, 22, 19, 16, 13, 10], "falling"),
    ([10, 18, 23, 18, 12, 17], "oscillating"),
    ([10, 13, 16, 19, 220, 223], "abrupt_step"),
])
def test_eight_bit_sensor_trends(values, trend):
    w = CANWindow.from_frames([CANFrame(i * .01, 0x321, 1, bytes([v])) for i, v in enumerate(values)])
    roles = GroundTruthExplainer()(w).id_statistics["0x321"]["roles"]
    assert roles[0]["role"] == "continuous_sensor"
    assert roles[0]["byte_start"] == roles[0]["byte_end"] == 0
    assert roles[0]["trend"] == trend


def test_static_synthetic_dbc_does_not_depend_on_payload_or_labels(corpus):
    _, _, w, _ = corpus
    altered = w.copy()
    altered.payload[:] = 255
    altered.is_attack[:] = True
    altered.attack_types[:] = 5
    assert synthesize_dbc_for_window(w) == synthesize_dbc_for_window(altered)


def test_clock_scaling_facts_and_calibration_are_synchronized(corpus):
    _, cal, w, _ = corpus
    out, scaled, factor = ClockRateScaling().apply(w, cal, factor=1.25)
    before, after = GroundTruthExplainer()(w, cal), GroundTruthExplainer()(out, scaled)
    assert after.duration_ms == pytest.approx(before.duration_ms * factor)
    for key in before.active_can_ids:
        for field in ("measured_period_ms", "calibrated_period_ms"):
            assert after.id_statistics[key][field] == pytest.approx(before.id_statistics[key][field] * factor)
    for a, b in zip(before.frame_facts, after.frame_facts):
        if a["deviation_pct"] is not None:
            assert b["deviation_pct"] == pytest.approx(a["deviation_pct"], abs=1e-9)


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_dataset_stage_supervision_matches_post_augmentation_window(corpus, tokenizer, stage):
    _, cal, w, _ = corpus
    ds = CANMultimodalDataset([w], tokenizer, cal, stage=stage, samples_per_epoch=30,
                              permutation_probability=1., clock_probability=1.)
    for i in range(len(ds)):
        item = ds[i]
        task = item["task"]
        assert (task.task_type in STAGE1_TASKS) == (stage == 1)
        decoded = (item["can_features"]["id_nibbles"].numpy() << np.arange(28, -1, -4)).sum(-1)
        np.testing.assert_array_equal(decoded, task.window.arbitration_ids)
        np.testing.assert_array_equal(item["frame_labels"].numpy(), task.window.is_attack)
        assert bool(item["win_labels"]) == bool(task.window.is_attack.any())
        assert int(item["attack_type_labels"]) == list(AttackType).index(task.facts.attack_type)
        if task.task_type in JSON_TASKS:
            check_truth(task)


def test_stratification_preserves_eight_task_curriculum_when_supported(corpus, tokenizer):
    _, cal, w, _ = corpus
    ds = CANMultimodalDataset([w], tokenizer, cal, samples_per_epoch=6000, seed=11)
    sampler = StratifiedCANBatchSampler(ds, 20, num_batches=1000, seed=19)
    assert sampler.task_mix_preserved
    counts = Counter()
    for batch in sampler:
        assert sum(ds.window_labels[i] for i in batch) == 13
        counts.update(ds.plan[i][1] for i in batch)
    for task, probability in TASK_PROBABILITIES.items():
        assert abs(counts[task] / 20000 - probability) < .015
