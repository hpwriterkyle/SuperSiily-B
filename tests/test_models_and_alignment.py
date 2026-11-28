"""WP3 acceptance using real offline Qwen3.5 and the WP2 data pipeline."""
import json

import pytest
import torch
from safetensors.torch import load_file

from can_llm_ids.data.augmentations import SyncedIDPermutation
from can_llm_ids.data.dataset import CANMultimodalDataset, CANMultimodalCollator, build_offline_tokenizer
from can_llm_ids.features.tokenizer import CANFrameTokenizer
from can_llm_ids.features.calibrator import OnlineVehicleCalibrator
from can_llm_ids.models import (
    CANBridgeConfig, CANBridgeHead, BidirectionalRelationalMHA, CANQwenModel, LoRASetupConfig,
    RMSNorm, build_compact_qwen35_config, load_qwen35_backbone,
    save_git_portable_checkpoint, load_git_portable_checkpoint,
)
from can_llm_ids.schema import CANFrame, CANWindow, AlertOutput


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(min(old, 4))
    yield
    torch.set_num_threads(old)


@pytest.fixture
def tokenizer():
    return build_offline_tokenizer()


def small_config(**kwargs):
    return CANBridgeConfig(d_can=64, num_heads=4, ffn_intermediate_size=128, d_llm=128, dropout=0., **kwargs)


def window(n=64):
    return CANWindow.from_frames([CANFrame(i * .01, 0x123 + i % 3, 8,
        bytes([i % 256, (i * 3) % 256, 0, 0, 0, 0, i % 16, 0])) for i in range(n)])


def features(w=None):
    return {k: torch.from_numpy(v).unsqueeze(0) for k, v in CANFrameTokenizer()(w if w is not None else window()).items()}


def to_device(batch):
    return {k: v.to(DEVICE) for k, v in batch.items()}


def make_model(tokenizer, *, dtype=torch.float32, lora=True, vocab_size=600):
    torch.manual_seed(17)
    backbone = load_qwen35_backbone(config=build_compact_qwen35_config(vocab_size=vocab_size))
    model = CANQwenModel(backbone, tokenizer, small_config(),
        lora_config=LoRASetupConfig(r=4, lora_alpha=8, lora_dropout=0.) if lora else None)
    return model.to(device=DEVICE, dtype=dtype)


def samples(tokenizer):
    dataset = CANMultimodalDataset([window(), window(5)], tokenizer, construct_twins=False,
        task_type="T8_fast_soc_alert", language="en", permutation_probability=0., clock_probability=0.)
    return [dataset[0], dataset[1]]


def assert_gradients(module, name_filter=lambda name: True):
    gradients = [p.grad for n, p in module.named_parameters() if name_filter(n) and p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert sum(g.float().abs().sum().item() for g in gradients) > 0


def test_config_and_four_layers_bidirectional_flow():
    assert CANBridgeConfig().num_layers == 4
    for kwargs in (dict(d_can=63), dict(num_layers=0), dict(num_heads=0)):
        with pytest.raises(ValueError):
            CANBridgeConfig(**kwargs)
    torch.manual_seed(2)
    bridge = CANBridgeHead(small_config()).eval()
    assert len(bridge.encoder.layers) == 4
    batch = features()
    with torch.no_grad():
        before = bridge(batch, output_attentions=True)
        batch["payload_bytes"][:, 60] = 255
        batch["payload_bits"][:, 60] = 1
        after = bridge(batch)
    assert not torch.equal(before.h_frames[:, 10], after.h_frames[:, 10])
    assert before.projected_tokens.shape == (1, 65, 128)
    assert len(before.attentions) == 4
    assert all(a.shape == (1, 4, 65, 65) for a in before.attentions)
    assert (before.attentions[0][:, :, 11, 61] > 0).all()
    assert (before.attentions[0][:, :, 61, 11] > 0).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_padding_exact_invariance_and_extremes(dtype):
    bridge = CANBridgeHead(small_config()).to(DEVICE, dtype).eval()
    batch = to_device(features(window(1)))
    altered = {k: v.clone() for k, v in batch.items()}
    for name, maximum in (("id_nibbles", 15), ("local_slot_id", 63), ("dlc", 8), ("payload_bytes", 255)):
        altered[name][:, 1:] = maximum
    altered["cont_feats"][:, 1:] = 123
    altered["payload_bits"][:, 1:] = 1
    altered["raw_can_ids"][:, 1:] = 0x1FFFFFFF
    altered["timestamps"][:, 1:] = torch.finfo(torch.float32).max
    with torch.no_grad():
        first, second = bridge(batch, output_attentions=True), bridge(altered)
    for a, b in ((first.h_cls, second.h_cls), (first.h_frames[:, 0], second.h_frames[:, 0]),
                 (first.win_logit, second.win_logit), (first.projected_tokens, second.projected_tokens)):
        assert torch.equal(a, b)
    assert (first.h_frames[:, 1:] == 0).all()
    assert all((a[:, :, :, 2:] == 0).all() and (a[:, :, 2:] == 0).all() for a in first.attentions)
    extreme = CANWindow.from_frames([CANFrame(t, 0x1FFFFFFF, 0, b"", is_extended_id=True)
                                    for t in (0., 0., -.002, 1e30, 2e30)])
    output = bridge(to_device(features(extreme)), output_attentions=True)
    assert all(torch.isfinite(t).all() for t in (output.h_cls, output.h_frames, output.projected_tokens,
                                               output.win_logit, output.frame_logits, *output.attentions))
    (output.win_logit.float().sum() + output.projected_tokens.float().square().mean()).backward()
    assert_gradients(bridge)
    # Empty windows remain numerically defined (the inference API rejects them).
    empty = bridge(to_device(features(CANWindow.from_frames([]))))
    assert torch.isfinite(empty.projected_tokens).all() and torch.isfinite(empty.win_logit).all()


def test_same_id_bijection_and_padded_negative_ids():
    original = window(8)
    remapped, _, _ = SyncedIDPermutation(seed=81).apply(original, OnlineVehicleCalibrator.uncalibrated(), force=True)
    a, b = features(original), features(remapped)
    mha = BidirectionalRelationalMHA(small_config())
    with torch.no_grad():
        mha.beta_same_id.fill_(2.)
    old = mha.same_id_matrix(a["raw_can_ids"], a["frame_mask"])
    new = mha.same_id_matrix(b["raw_can_ids"], b["frame_mask"])
    assert torch.equal(old, new) and old[0, 0, 3]
    assert not old[:, 8:, :].any() and not old[:, :, 8:].any()
    assert (a["raw_can_ids"][:, 8:] == -1).all()
    assert torch.equal(mha.relational_bias(a["timestamps"], a["raw_can_ids"], a["frame_mask"]),
                       mha.relational_bias(b["timestamps"], b["raw_can_ids"], b["frame_mask"]))


def test_single_frame_aux_gradient_and_detached_cue():
    bridge = CANBridgeHead(small_config())
    h_cls = torch.randn(1, 64, requires_grad=True)
    frames = torch.randn(1, 64, 64, requires_grad=True)
    mask = torch.zeros(1, 64, dtype=torch.bool)
    mask[:, 0] = True
    win, _, logits = bridge.aux_head(h_cls, frames, mask)
    gradient = torch.autograd.grad(win.sum(), logits, retain_graph=True)[0]
    assert gradient[0, 0].abs() > .5 and not gradient[0, 1:].any()
    win.sum().backward()
    assert frames.grad[0, 0].abs().sum() > 0 and not frames.grad[0, 1:].any()
    hidden = torch.randn(1, 65, 64)
    win = torch.zeros(1, requires_grad=True)
    logits = torch.randn(1, 64, requires_grad=True)
    before = bridge.projector(hidden, win, logits, mask)
    changed = logits.detach().clone()
    changed[:, 1:] = 1000
    assert torch.equal(before, bridge.projector(hidden, win, changed, mask))
    before.sum().backward()
    assert win.grad is None and logits.grad is None
    bridge.projector.config.detach_aux_cue = False
    bridge.projector(hidden, win, logits, mask).sum().backward()
    assert win.grad.abs().sum() > 0 and logits.grad[0, 0].abs() > 0
    assert not logits.grad[0, 1:].any()


def test_rmsnorm_and_deterministic_new_rows_and_anchors(tokenizer):
    norm = RMSNorm(4).to(torch.bfloat16)
    x = torch.tensor([[10000., 20000., 30000., 40000.]], dtype=torch.bfloat16)
    expected = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype)
    assert torch.equal(norm(x), expected)
    model = make_model(tokenizer, lora=False, vocab_size=300)
    for module in (model.qwen.get_input_embeddings(), model.qwen.get_output_embeddings()):
        # Initialization happened on CPU before moving the model to CUDA.
        weight = module.weight.detach().cpu()
        mean = weight[:300].float().mean(0)
        assert torch.equal(weight[300:], mean.expand_as(weight[300:]))
    ids = torch.tensor(tokenizer.encode("#60", add_special_tokens=False), device=DEVICE)
    assert torch.equal(model.can_bridge.projector.anchor_embeds[61].cpu(),
                       model.qwen.get_input_embeddings()(ids).cpu().mean(0))
    assert model.can_bridge.config.d_llm == model.qwen.config.text_config.hidden_size == 128


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_real_qwen_lora_stages_and_forward_backward(tokenizer, dtype):
    model = make_model(tokenizer, dtype=dtype)
    assert model.qwen.base_model.model.model.visual is None
    assert len(model.can_bridge.encoder.layers) == 4
    names = [n for n, _ in model.qwen.named_parameters() if "lora_" in n]
    assert any("in_proj_qkv" in n for n in names) and any("q_proj.lora_" in n for n in names)
    batch = to_device(CANMultimodalCollator(tokenizer)(samples(tokenizer)))
    model.configure_training_stage(1)
    assert all(p.requires_grad for p in model.can_bridge.parameters())
    assert not any(p.requires_grad for p in model.qwen.parameters())
    output = model(batch)
    assert torch.isfinite(output.loss)
    output.lm_loss.backward()
    assert_gradients(model.can_bridge.stem)
    assert_gradients(model.can_bridge.projector)
    assert not any(p.grad is not None for p in model.qwen.parameters())
    model.zero_grad(set_to_none=True)
    for stage in (2, 3):
        model.configure_training_stage(stage)
        assert all(p.requires_grad == ("lora_" in n) for n, p in model.qwen.named_parameters())
    model.configure_training_stage(2)
    output = model(**batch)
    assert torch.isfinite(output.logits).all() and torch.isfinite(output.loss)
    assert output.frame_logits.shape == (2, 64) and output.attack_type_logits.shape == (2, 6)
    output.loss.backward()
    assert_gradients(model.can_bridge)
    assert_gradients(model.qwen, lambda n: "lora_" in n)
    assert all(p.grad is None for n, p in model.qwen.named_parameters() if "lora_" not in n)
    summary = model.trainable_parameter_summary()
    assert 0 < summary["qwen"]["trainable"] < summary["qwen"]["total"]
    with pytest.raises(ValueError):
        model.configure_training_stage(0)


def test_placeholder_scatter_positions_and_ablation(tokenizer):
    model = make_model(tokenizer).eval()
    batch = to_device(CANMultimodalCollator(tokenizer, inference_mode=True)(samples(tokenizer)))
    bridge = model.can_bridge(batch)
    cls = batch["input_ids"] == model.special_token_ids["<|can_cls|>"]
    frames = batch["input_ids"] == model.special_token_ids["<|can_frame|>"]
    built = model.build_multimodal_inputs_embeds(batch["input_ids"], bridge.projected_tokens,
                                               attention_mask=batch["attention_mask"])
    assert torch.equal(built["position_ids"], batch["position_ids"])
    assert torch.equal(built["inputs_embeds"][cls], bridge.projected_tokens[:, 0])
    assert torch.equal(built["inputs_embeds"][frames], bridge.projected_tokens[:, 1:].flatten(0, 1))
    plain = model.qwen.get_input_embeddings()(batch["input_ids"])
    assert torch.equal(built["inputs_embeds"][~(cls | frames)], plain[~(cls | frames)])
    for ablation in ("zero", "shuffle"):
        ablated = model.build_multimodal_inputs_embeds(batch["input_ids"], bridge.projected_tokens,
            attention_mask=batch["attention_mask"], ablate_can_tokens=ablation)
        assert not torch.equal(ablated["inputs_embeds"][frames], built["inputs_embeds"][frames])
        if ablation == "zero":
            assert (ablated["inputs_embeds"][cls | frames] == 0).all()
        else:
            assert torch.equal(ablated["inputs_embeds"][frames], bridge.projected_tokens[:, 1:].roll(1, 1).flatten(0, 1))
        with torch.no_grad():
            a, b = model(batch).logits, model(batch, ablate_can_tokens=ablation).logits
        assert not torch.equal(a, b)
    for slot in (cls, frames):
        broken = batch["input_ids"].clone()
        first = slot[0].nonzero()[0]
        broken[0, first] = tokenizer.pad_token_id
        with pytest.raises(ValueError, match="placeholder"):
            model.build_multimodal_inputs_embeds(broken, bridge.projected_tokens)
    with pytest.raises(ValueError, match="ablate"):
        model.build_multimodal_inputs_embeds(batch["input_ids"], bridge.projected_tokens, ablate_can_tokens="unknown")


def test_custom_question_with_real_generation(tokenizer, monkeypatch):
    model = make_model(tokenizer)
    question = "请分析周期与载荷变化，并说明证据不足之处。"
    render = tokenizer.apply_chat_template
    messages = []
    def capture(conversation, **kwargs):
        messages.extend(conversation)
        return render(conversation, **kwargs)
    monkeypatch.setattr(tokenizer, "apply_chat_template", capture)
    result = model.predict_and_explain(window(5), user_prompt=question, force_explain=True, max_new_tokens=2)
    assert result.used_llm and result.used_fallback
    content = messages[1]["content"]
    assert question in content and "Schema: alert" in content
    assert content.count("<|can_cls|>") == 1
    assert content.count("<|can_frame|>") == 64
    for invalid in ("  ", "Explain <|can_frame|>"):
        with pytest.raises(ValueError, match="user_prompt"):
            model.predict_and_explain(window(5), user_prompt=invalid, force_explain=True)


def test_fast_path_generation_left_padding_and_fallback(tokenizer, monkeypatch):
    model = make_model(tokenizer)
    items = samples(tokenizer)
    # Ensure unequal prompt lengths while preserving the actual CAN placeholders.
    items[1]["prompt_ids"] = torch.cat((torch.tensor(tokenizer.encode("Short preface. ", add_special_tokens=False)), items[1]["prompt_ids"]))
    batch = to_device(CANMultimodalCollator(tokenizer, inference_mode=True)(items))
    assert (batch["attention_mask"][:, 0] == 0).any()
    fast = model.predict_fast(batch)
    assert fast["win_probability"].shape == (2,) and fast["frame_probabilities"].shape == (2, 64)
    assert not fast["frame_probabilities"][1, 5:].any()
    responses = model.generate_response(batch, max_new_tokens=3)
    assert len(responses) == 2 and all(isinstance(x, str) for x in responses)
    assert model.training  # inference helpers restore caller mode
    model.calibration_thresholds["window_threshold"] = 1.
    def forbidden(*args, **kwargs):
        raise AssertionError("fast screening must not call Qwen")
    with monkeypatch.context() as patch:
        patch.setattr(model.qwen, "forward", forbidden)
        patch.setattr(model.qwen, "generate", forbidden)
        skipped = model.predict_and_explain(window(5))
    assert not skipped.used_llm and not skipped.alert.alert
    forced = model.predict_and_explain(window(5), force_explain=True, max_new_tokens=2)
    assert forced.used_llm and isinstance(forced.alert, AlertOutput)
    assert forced.used_fallback  # a random tiny Qwen cannot emit full JSON in 2 tokens
    # Controlled text tests the decode contract separately from real generation.
    generated_ids = torch.tensor([tokenizer.encode("new only", add_special_tokens=False)], device=DEVICE)
    with monkeypatch.context() as patch:
        patch.setattr(model.qwen, "generate", lambda **kw: generated_ids)
        assert model.generate_response({k: v[:1] if k != "position_ids" else v[:, :1] for k, v in batch.items()}) == ["new only"]
    model.calibration_thresholds.update(window_threshold=0., frame_threshold=1.)
    with monkeypatch.context() as patch:
        patch.setattr(model, "generate_response", lambda *a, **kw: ["malformed"])
        fallback = model.predict_and_explain(window(5))
    assert fallback.used_llm and fallback.used_fallback and fallback.alert.alert
    assert len(fallback.alert.anomalous_frame_indices) == 1
    index = fallback.alert.anomalous_frame_indices[0]
    assert fallback.alert.target_can_ids == [f"0x{int(window(5).arbitration_ids[index]):03X}"]
    valid = skipped.alert.model_dump_json()
    with monkeypatch.context() as patch:
        patch.setattr(model, "generate_response", lambda *a, **kw: [valid])
        parsed = model.predict_and_explain(window(5), force_explain=True)
    assert not parsed.used_fallback and parsed.alert == skipped.alert


@pytest.mark.parametrize("indices,targets,expected", [
    ([0, 1, 3], ["0x123"], [0, 3]),
    ([0, 3], ["0x123", "0x777"], [0, 3]),
    ([0, 1, 3], ["0x123", "0x124"], [0, 1, 3]),
    ([0, 1, 3], ["0x777"], None),
    ([0, 5], ["0x123"], None),
    ([-1, 0], ["0x123"], None),
])
def test_inference_reconciles_interleaved_frames_without_overriding_llm(
        tokenizer, monkeypatch, indices, targets, expected):
    model = make_model(tokenizer)
    # A normal fast-path decision must not overwrite a forced LLM attack.
    model.calibration_thresholds["window_threshold"] = 1.
    raw = json.dumps(dict(alert=True, severity="high", attack_type="DoS", confidence=.9,
        anomalous_frame_indices=indices, target_can_ids=targets, forensic_summary="Observed burst."))
    budgets = []
    def generate(*args, **kwargs):
        budgets.append(kwargs["max_new_tokens"])
        return [raw]
    monkeypatch.setattr(model, "generate_response", generate)
    result = model.predict_and_explain(window(5), force_explain=True)
    assert budgets == [640] and result.raw_text == raw and result.used_llm
    assert result.used_fallback == (expected is None)
    if expected is not None:
        assert result.alert.alert
        assert result.alert.anomalous_frame_indices == expected
        assert set(result.alert.target_can_ids) == {f"0x{int(window(5).arbitration_ids[i]):03X}" for i in expected}


@pytest.mark.parametrize("save_dtype", [torch.float32, torch.bfloat16])
def test_portable_multishard_roundtrip(tokenizer, tmp_path, save_dtype):
    model = make_model(tokenizer).eval()
    model.configure_training_stage(2)
    # Nonzero adapter B weights make adapter restoration observable.
    with torch.no_grad():
        for name, parameter in model.qwen.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=.01)
        ids = list(model.special_token_ids.values())
        model.qwen.get_input_embeddings().weight[ids] += .1
        model.qwen.get_output_embeddings().weight[ids] += .2
    model.calibration_thresholds = {"window_threshold": .73, "frame_threshold": .61}
    target = tmp_path / "export"
    manifest = save_git_portable_checkpoint(model, target, max_shard_size_bytes=512 * 1024,
                                            save_dtype=save_dtype, extra_metadata={"run": "offline"})
    shards = list(target.glob("*.safetensors"))
    assert len(shards) > 1 and len(shards) == len(manifest["shards"])
    assert all(f.stat().st_size <= 512 * 1024 for f in target.iterdir())
    assert {f.name for f in target.glob("*.json")} == {
        "bridge_config.json", "lora_config.json", "calibration_thresholds.json", "tokenizer_special_tokens.json",
        "model.safetensors.index.json", "export_manifest.json"}
    state = {k: v for file in shards for k, v in load_file(str(file)).items()}
    assert all(k.startswith("can_bridge.") or (k.startswith("lora_adapter.") and "lora_" in k)
               or k in ("special_tokens.input_embeddings", "special_tokens.lm_head") for k in state)
    assert not any("base_layer" in key for key in state)
    assert state["special_tokens.input_embeddings"].shape == (4, 128)
    clone = make_model(tokenizer).eval()
    base = next(p for n, p in clone.qwen.named_parameters() if "q_proj.base_layer.weight" in n)
    before_base = base.detach().clone()
    report = load_git_portable_checkpoint(clone, target)
    assert report["missing_keys"] == report["unexpected_keys"] == []
    assert torch.equal(base, before_base)
    assert clone.calibration_thresholds == model.calibration_thresholds
    for name, value in clone.can_bridge.state_dict().items():
        assert torch.equal(value.cpu(), state[f"can_bridge.{name}"].to(value.dtype))
    batch = to_device(CANMultimodalCollator(tokenizer)(samples(tokenizer)))
    with torch.no_grad():
        old, new = model(batch), clone(batch)
    tolerance = 0. if save_dtype == torch.float32 else .02
    torch.testing.assert_close(old.logits, new.logits, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(old.win_logit, new.win_logit, atol=tolerance, rtol=tolerance)
    # A second load must be bit-accurate relative to the first restored model.
    load_git_portable_checkpoint(clone, target)
    with torch.no_grad():
        assert torch.equal(new.logits, clone(batch).logits)
    with pytest.raises(FileExistsError):
        save_git_portable_checkpoint(model, target)
    with pytest.raises(ValueError, match="indivisible"):
        save_git_portable_checkpoint(model, tmp_path / "too_small", max_shard_size_bytes=256)
    assert not (tmp_path / "too_small").exists()
    # Strict configuration validation occurs before copying any bridge tensors.
    config_file = target / "bridge_config.json"
    config = json.loads(config_file.read_text())
    config["num_layers"] = 3
    config_file.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="configuration"):
        load_git_portable_checkpoint(clone, target)
