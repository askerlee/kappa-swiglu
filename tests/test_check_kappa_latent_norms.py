import json
import math
from types import SimpleNamespace

import pytest
import torch

from nanochat.configuration_nanomoe_gpt import GPTConfig
from nanochat.gpt import MOELayer, Qwen3MLP, Qwen3MLPExperts
from scripts import check_kappa_latent_norms
from scripts.check_kappa_latent_norms import LatentNormProbe, ScalarStats


def test_zerosum_kappa_report_ignores_training_weights():
    config = GPTConfig(
        n_embd=4, n_exp=2, use_kappa_swiglu=True, kappa_input='top_logits',
        zerosum_kappa_alpha_weight=0.25, zerosum_kappa_bias_weight=0.5,
    )
    experts = Qwen3MLPExperts(config).eval()
    disabled_experts = Qwen3MLPExperts(config).eval()
    disabled_experts.set_kappa_swiglu_enabled(False)
    model = torch.nn.Sequential(experts, disabled_experts)
    model.config = config
    with torch.no_grad():
        experts.kappa_scale[0, 0].fill_(1)
        experts.kappa_scale[0, 1].fill_(-3)
        experts.kappa_bias.fill_(1)
        disabled_experts.kappa_scale.fill_(100)
        disabled_experts.kappa_bias.fill_(100)
    report = check_kappa_latent_norms.summarize_zerosum_kappa_loss(model)
    assert report == dict(
        expert_count=2, alpha_loss=10.0, bias_loss=2.0, total_loss=12.0,
        mean_alpha_loss=5.0, mean_bias_loss=1.0, mean_total_loss=6.0,
        mean_abs_alpha_mean=2.0, mean_abs_bias_mean=1.0,
    )


def test_expert_summary_uses_equal_weight_and_excludes_empty_experts():
    summaries = {}
    for expert_idx, values in enumerate(([1.0, 3.0], [10.0], [])):
        stats = ScalarStats()
        stats.observe(torch.tensor(values))
        summaries[f"layer.expert{expert_idx}/baseline/output_norm"] = stats.summary()
    aggregate = check_kappa_latent_norms.summarize_experts(["layer"], summaries)["layer/baseline/output_norm"]
    assert aggregate["expert_count"] == 3
    assert aggregate["observed_experts"] == 2
    assert aggregate["mean"]["mean"] == pytest.approx(6)
    assert aggregate["mean"]["std"] == pytest.approx(4)
    assert aggregate["std"]["mean"] == pytest.approx(0.5)
    assert aggregate["std"]["std"] == pytest.approx(0.5)
    assert aggregate["cv"]["mean"] == pytest.approx(0.25)
    assert aggregate["cv"]["std"] == pytest.approx(0.25)


def test_norm_cv_is_scale_invariant_and_detects_uniformization():
    original = ScalarStats()
    scaled = ScalarStats()
    uniform = ScalarStats()
    original.observe(torch.tensor([1.0, 2.0, 3.0]))
    scaled.observe(torch.tensor([10.0, 20.0, 30.0]))
    uniform.observe(torch.tensor([2.0, 2.0, 2.0]))
    assert original.summary()["cv"] == pytest.approx(math.sqrt(2 / 3) / 2)
    assert scaled.summary()["cv"] == pytest.approx(original.summary()["cv"])
    assert uniform.summary()["cv"] == 0


def test_streaming_merge_matches_combined_and_tracks_nonfinite():
    first = ScalarStats()
    second = ScalarStats()
    first.observe(torch.tensor([1.0, 2.0, float("nan")]))
    second.observe(torch.tensor([3.0, 4.0, float("inf")]))
    first.merge(second)
    summary = first.summary()
    assert summary["count"] == 4
    assert summary["nonfinite"] == 2
    assert summary["mean"] == pytest.approx(2.5)
    assert summary["std"] == pytest.approx(math.sqrt(1.25))
    empty = ScalarStats()
    assert empty.summary()["cv"] is None
    empty.observe(torch.zeros(3))
    assert empty.summary()["cv"] is None


class FakeExperts(Qwen3MLPExperts):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.use_kappa_swiglu = True
        self.kappa_swiglu_enabled = True

    def forward(self, inputs, valid_score_mask=None):
        return torch.nn.functional.normalize(inputs, dim=-1) if self.kappa_swiglu_enabled else inputs


def test_probe_pairs_same_inputs_excludes_padding_and_restores_toggle():
    experts = FakeExperts()
    model = torch.nn.Sequential(experts)
    probe = LatentNormProbe(per_expert=True)
    assert probe.install(model) == ["0"]
    inputs = torch.tensor([[[1.0, 0.0], [3.0, 0.0], [999.0, 999.0]]])
    mask = torch.tensor([[True, True, False]])
    try:
        enabled_output = experts(inputs, valid_score_mask=mask)
        assert experts.kappa_swiglu_enabled
        torch.testing.assert_close(enabled_output[0, :2], torch.tensor([[1.0, 0.0], [1.0, 0.0]]))
        experts.set_kappa_swiglu_enabled(False)
        probe.mode = "disabled"
        experts(inputs, valid_score_mask=mask)
        summary = probe.summaries()
        assert summary["0/enabled/input_norm"]["mean"] == 2
        assert summary["0/enabled/output_norm"]["count"] == 2
        assert summary["0/enabled/output_norm"]["cv"] == 0
        assert summary["0/local_disabled/output_norm"]["cv"] == pytest.approx(0.5)
        assert summary["0/local/output_cosine"]["mean"] == pytest.approx(1)
        assert summary["0.expert0/enabled/input_norm"]["count"] == 2
        assert summary["0/disabled/output_norm"]["mean"] == 2
    finally:
        probe.remove()
    assert not experts._forward_hooks


def test_probe_requires_expert_validity_mask():
    experts = FakeExperts()
    probe = LatentNormProbe()
    inputs = torch.ones(1, 2, 2)
    with pytest.raises(RuntimeError, match="validity mask"):
        probe.hook("experts", experts, (inputs,), {}, inputs)


@pytest.mark.parametrize("has_kappa", [False, True])
def test_real_dense_probe_matches_native_ablation(has_kappa):
    config = SimpleNamespace(
        n_embd=4, use_kappa_swiglu=has_kappa, constant_kappa_bias_dense_layers=True,
        kappa_input_constant=1.0,
    )
    dense = Qwen3MLP(config, layer_idx=0).eval()
    if has_kappa:
        with torch.no_grad():
            dense.kappa_bias.fill_(0.5)
    inputs = torch.randn(2, 3, 4)
    with torch.inference_mode():
        enabled = dense(inputs)
        dense.set_kappa_swiglu_enabled(False)
        disabled = dense(inputs)
        dense.set_kappa_swiglu_enabled(True)
        probe = LatentNormProbe()
        probe.install(torch.nn.Sequential(dense))
        try:
            actual = dense(inputs)
        finally:
            probe.remove()
    torch.testing.assert_close(actual, enabled)
    summary = probe.summaries()
    if has_kappa:
        assert summary["0/local_disabled/output_norm"]["mean"] == pytest.approx(disabled.float().norm(dim=-1).mean().item())
    else:
        assert "0/local_disabled/output_norm" not in summary
    assert summary["0/enabled/output_norm"]["mean"] == pytest.approx(enabled.float().norm(dim=-1).mean().item())
    assert dense.kappa_swiglu_enabled is has_kappa


@pytest.mark.parametrize("has_kappa", [False, True])
@pytest.mark.parametrize("mixed_precision", [False, True])
@pytest.mark.parametrize("normalize_output", [False, True])
def test_dense_swiglu_norms_match_explicit_branches(has_kappa, mixed_precision, normalize_output):
    dense = Qwen3MLP(SimpleNamespace(
        n_embd=4, use_kappa_swiglu=has_kappa, constant_kappa_bias_dense_layers=True,
        kappa_input_constant=1.0, swiglu_norm_output=normalize_output,
    ), layer_idx=0).eval()
    if has_kappa:
        with torch.no_grad():
            dense.kappa_bias.fill_(0.5)
    inputs = torch.randn(1, 3, 4)
    mask = torch.tensor([[True, True, False]])
    probe = LatentNormProbe(norm_location="swiglu")
    probe.mode = "enabled" if has_kappa else "baseline"
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed_precision):
        gate = dense.gate_proj(inputs)
        up = dense.c_fc(inputs)
        pre = torch.cat((gate.float(), up.float()), dim=-1)
        disabled_gate = dense.act_fn(gate)
        if has_kappa:
            slope = math.exp(math.log(2.0) * math.tanh(0.5))
            activated_gate = gate * torch.sigmoid(gate * torch.tensor(slope, dtype=gate.dtype))
        else:
            activated_gate = disabled_gate
        product = activated_gate * up
        disabled_product = disabled_gate * up
        if normalize_output:
            model_activated_gate = torch.nn.functional.rms_norm(activated_gate, (dense.intermediate_size,))
        else:
            model_activated_gate = activated_gate
        expected = dense.c_proj(model_activated_gate * up)
        try:
            probe.install(torch.nn.Sequential(dense))
            actual = dense(inputs, valid_token_mask=mask)
        finally:
            probe.remove()
    torch.testing.assert_close(actual, expected)
    summaries = probe.summaries()
    mode = probe.mode
    assert summaries[f"0/{mode}/input_norm"]["mean"] == pytest.approx(pre.norm(dim=-1)[mask].mean().item())
    assert summaries[f"0/{mode}/output_norm"]["mean"] == pytest.approx(product.float().norm(dim=-1)[mask].mean().item())
    assert summaries[f"0/{mode}/output_norm"]["count"] == 2
    if has_kappa:
        assert summaries["0/local_disabled/output_norm"]["mean"] == pytest.approx(disabled_product.float().norm(dim=-1)[mask].mean().item())
    assert not dense.gate_proj._forward_hooks
    assert not dense.c_fc._forward_hooks
    assert not dense.c_proj._forward_pre_hooks
    assert not probe.activations


@pytest.mark.parametrize("kappa_input", ["router_probs", "top_logits"])
@pytest.mark.parametrize("has_kappa", [False, True])
@pytest.mark.parametrize("mixed_precision", [False, True])
@pytest.mark.parametrize("normalize_output", [False, True])
def test_expert_swiglu_norms_match_explicit_branches(kappa_input, has_kappa, mixed_precision, normalize_output):
    experts = Qwen3MLPExperts(GPTConfig(
        n_embd=4, n_exp=2, use_kappa_swiglu=has_kappa,
        kappa_input=kappa_input,
        swiglu_norm_output=normalize_output,
    ), layer_idx=0).eval()
    with torch.no_grad():
        for parameter in experts.parameters():
            parameter.uniform_(-0.3, 0.3)
    inputs = torch.randn(2, 3, 4)
    scores = torch.randn(2, 3)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    probe = LatentNormProbe(per_expert=True, norm_location="swiglu")
    probe.mode = "enabled" if has_kappa else "baseline"
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed_precision):
        gate = torch.bmm(inputs, experts.gate_proj)
        up = torch.bmm(inputs, experts.c_fc)
        pre = torch.cat((gate.float(), up.float()), dim=-1)
        disabled_gate = experts.act_fn(gate)
        activated_gate = experts._apply_kappa_slope_scaled_activation_inference(gate, scores) if has_kappa else disabled_gate
        product = activated_gate * up
        disabled_product = disabled_gate * up
        if normalize_output:
            model_activated_gate = torch.nn.functional.rms_norm(activated_gate, (experts.intermediate_size,))
        else:
            model_activated_gate = activated_gate
        expected = torch.bmm(model_activated_gate * up, experts.c_proj)
        try:
            probe.install(torch.nn.Sequential(experts))
            actual = experts(inputs, selected_gate_scores=scores, valid_score_mask=mask)
        finally:
            probe.remove()
    torch.testing.assert_close(actual, expected)
    summaries = probe.summaries()
    mode = probe.mode
    assert summaries[f"0/{mode}/input_norm"]["mean"] == pytest.approx(pre.norm(dim=-1)[mask].mean().item())
    assert summaries[f"0/{mode}/output_norm"]["mean"] == pytest.approx(product.float().norm(dim=-1)[mask].mean().item())
    assert summaries[f"0/{mode}/output_norm"]["count"] == 3
    assert summaries[f"0.expert1/{mode}/output_norm"]["count"] == 1
    if has_kappa:
        assert summaries["0/local_disabled/output_norm"]["mean"] == pytest.approx(disabled_product.float().norm(dim=-1)[mask].mean().item())
    assert "_apply_gate_activation" not in experts.__dict__
    assert "_apply_kappa_slope_scaled_activation" not in experts.__dict__
    assert experts.kappa_swiglu_enabled is has_kappa
    assert not probe.activations


@pytest.mark.parametrize("kappa_input", ["router_probs", "top_logits"])
@pytest.mark.parametrize("has_kappa", [False, True])
def test_native_moe_dispatch_with_probe(kappa_input, has_kappa):
    layer = MOELayer(GPTConfig(
        n_embd=4, n_exp=2, moe_top_k=1, use_kappa_swiglu=has_kappa,
        kappa_input=kappa_input,
        use_aux_loss=False, use_router_z_loss=False, router_tie_noise_steps=0,
    ), layer_idx=0).eval()
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.uniform_(-0.3, 0.3)
    inputs = torch.randn(1, 8, 4)
    probe = LatentNormProbe(per_expert=True)
    with torch.inference_mode():
        expected = layer(inputs)
        assert probe.install(layer) == ["experts"]
        try:
            actual = layer(inputs)
            probe.mode = "disabled"
            layer.experts.set_kappa_swiglu_enabled(False)
            layer(inputs)
        finally:
            probe.remove()
    torch.testing.assert_close(actual, expected)
    summaries = probe.summaries()
    assert 0 < summaries["experts/enabled/input_norm"]["count"] <= 8
    if has_kappa:
        assert summaries["experts/local_disabled/output_norm"]["count"] == summaries["experts/enabled/output_norm"]["count"]
    else:
        assert "experts/local_disabled/output_norm" not in summaries
    assert all(stats["nonfinite"] == 0 for stats in summaries.values())


@pytest.mark.parametrize("has_kappa", [False, True])
@pytest.mark.parametrize("per_expert", [False, True])
def test_main_pairs_batches_reports_ntp_loss_and_writes_json(monkeypatch, tmp_path, capsys, has_kappa, per_expert):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = GPTConfig(zerosum_kappa_alpha_weight=0.25, zerosum_kappa_bias_weight=0.5)
            self.experts = FakeExperts()
            self.experts.use_kappa_swiglu = has_kappa
            self.experts.kappa_swiglu_enabled = has_kappa
            self.baseline_layer = FakeExperts()
            self.baseline_layer.use_kappa_swiglu = False
            self.baseline_layer.kappa_swiglu_enabled = False
            self.seen = []

        def forward(self, inputs, targets):
            self.seen.append(inputs.clone())
            mask = torch.ones(inputs.shape[:-1], dtype=torch.bool)
            output = self.experts(inputs, valid_score_mask=mask)
            self.baseline_layer(output, valid_score_mask=mask)
            return torch.tensor(9.0), {"ntp_loss": torch.tensor(2.0)}

    model = Model()
    monkeypatch.setattr(model.experts, "zerosum_kappa_expert_means", lambda: (torch.tensor([2.0, -2.0]), torch.ones(2)))
    output = tmp_path / "stats.json"
    args = SimpleNamespace(
        per_expert=per_expert, source="base", device_type="cpu", model_tag="test", step=None,
        eval_capacity=None, device_batch_size=1, eval_tokens=4, split="val", output=output, norm_location="mlp",
    )
    batches = [(torch.tensor([[[1.0, 0.0], [3.0, 0.0]]]), torch.zeros(1, 2, dtype=torch.long))] * 2
    monkeypatch.setattr(check_kappa_latent_norms, "parse_args", lambda: args)
    monkeypatch.setattr(check_kappa_latent_norms, "compute_init", lambda device_type: (False, 0, 0, 1, "cpu"))
    monkeypatch.setattr(check_kappa_latent_norms, "compute_cleanup", lambda: None)
    monkeypatch.setattr(check_kappa_latent_norms, "load_model", lambda *args, **kwargs: (
        model, None, {"step": 5, "model_config": {"sequence_len": 2}},
    ))
    monkeypatch.setattr(check_kappa_latent_norms, "build_loader", lambda *args: iter(batches))
    check_kappa_latent_norms.main()
    report = json.loads(output.read_text())
    assert report["tokens_per_mode"] == 4
    assert report["zerosum_kappa_loss"]["total_loss"] == (10.0 if has_kappa else 0.0)
    assert report["zerosum_kappa_loss"]["mean_total_loss"] == (5.0 if has_kappa else None)
    mode = "enabled" if has_kappa else "baseline"
    assert report["statistics"][f"model/{mode}/nll"]["mean"] == 2
    if per_expert:
        assert report["statistics"][f"experts.expert0/{mode}/output_norm"]["count"] == 4
        assert report["layer_kappa_enabled"]["experts.expert0"] is has_kappa
        assert report["layer_kappa_enabled"]["baseline_layer.expert0"] is False
    else:
        assert not any(".expert0" in key for key in report["statistics"])
    assert report["expert_summary"][f"experts/{mode}/output_norm"]["observed_experts"] == 1
    text = capsys.readouterr().out
    assert "Zero-sum kappa loss (unweighted):" in text
    assert ".expert0" not in text
    assert "mean +/- population std across observed experts" in text
    assert report["statistics"][f"baseline_layer/{mode}/output_norm"]["count"] == 4
    assert "baseline_layer/local_disabled/output_norm" not in report["statistics"]
    if has_kappa:
        assert report["modes"] == ["enabled", "disabled"]
        assert len(model.seen) == 4
        torch.testing.assert_close(model.seen[0], model.seen[1])
        torch.testing.assert_close(model.seen[2], model.seen[3])
        assert report["statistics"]["baseline_layer/enabled/input_norm"]["mean"] == 1
        assert report["statistics"]["baseline_layer/disabled/input_norm"]["mean"] == 2
    else:
        assert report["modes"] == ["baseline"]
        assert len(model.seen) == 2
        assert not any("local/" in key or "/enabled/" in key for key in report["statistics"])
    assert model.experts.kappa_swiglu_enabled is has_kappa
    assert not model.baseline_layer.kappa_swiglu_enabled
    assert not model.experts._forward_hooks
    assert not model.baseline_layer._forward_hooks


@pytest.mark.parametrize("has_kappa", [False, True])
def test_main_swiglu_records_boundary_definition(monkeypatch, tmp_path, capsys, has_kappa):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = GPTConfig()
            self.mlp = Qwen3MLP(SimpleNamespace(
                n_embd=4, use_kappa_swiglu=has_kappa, constant_kappa_bias_dense_layers=True,
                kappa_input_constant=1.0,
            ), layer_idx=0)
            if has_kappa:
                with torch.no_grad():
                    self.mlp.kappa_bias.fill_(0.5)

        def forward(self, inputs, targets):
            loss = self.mlp(inputs).float().square().mean()
            return loss, {"ntp_loss": loss}

    model = Model()
    output = tmp_path / "swiglu.json"
    args = SimpleNamespace(
        per_expert=False, source="base", device_type="cpu", model_tag="test", step=None,
        eval_capacity=None, device_batch_size=1, eval_tokens=2, split="val", output=output,
        norm_location="swiglu",
    )
    inputs = torch.randn(1, 2, 4)
    with torch.inference_mode():
        pre = torch.cat((model.mlp.gate_proj(inputs), model.mlp.c_fc(inputs)), dim=-1)
    monkeypatch.setattr(check_kappa_latent_norms, "parse_args", lambda: args)
    monkeypatch.setattr(check_kappa_latent_norms, "compute_init", lambda device_type: (False, 0, 0, 1, "cpu"))
    monkeypatch.setattr(check_kappa_latent_norms, "compute_cleanup", lambda: None)
    monkeypatch.setattr(check_kappa_latent_norms, "load_model", lambda *args, **kwargs: (
        model, None, {"step": 5, "model_config": {"sequence_len": 2}},
    ))
    monkeypatch.setattr(check_kappa_latent_norms, "build_loader", lambda *args: iter([(inputs, None)]))
    check_kappa_latent_norms.main()
    report = json.loads(output.read_text())
    mode = "enabled" if has_kappa else "baseline"
    assert report["norm_location"] == "swiglu"
    assert report["norm_definition"]["input"] == "concat(gate_proj(x), up_proj(x))"
    assert report["statistics"][f"mlp/{mode}/input_norm"]["mean"] == pytest.approx(pre.norm(dim=-1).mean().item())
    assert "SwiGLU norms: input=" in capsys.readouterr().out
    assert not model.mlp.gate_proj._forward_hooks


def test_swiglu_mode_rejects_bilinear_experts():
    experts = Qwen3MLPExperts(GPTConfig(n_embd=4, n_exp=2, bilinear_mlp_moe=True)).eval()
    probe = LatentNormProbe(norm_location="swiglu")
    with pytest.raises(ValueError, match="bilinear_mlp_moe"):
        probe.install(torch.nn.Sequential(experts))
    probe.remove()


@pytest.mark.parametrize("normalize_output", [False, True])
def test_swiglu_decomposition_matches_exact_identity_dense_and_experts(normalize_output):
    torch.manual_seed(0)
    dense = Qwen3MLP(SimpleNamespace(
        n_embd=4, use_kappa_swiglu=True, constant_kappa_bias_dense_layers=True,
        kappa_input_constant=1.0, swiglu_norm_output=normalize_output,
    ), layer_idx=0).eval()
    with torch.no_grad():
        dense.kappa_bias.fill_(0.4)
    x_dense = torch.randn(1, 1, 4)
    probe = LatentNormProbe(norm_location="swiglu")
    probe.mode = "enabled"
    with torch.inference_mode():
        probe.install(torch.nn.Sequential(dense))
        try:
            dense(x_dense)
        finally:
            probe.remove()
    s = probe.summaries()
    reconstructed_gain = (
        0.5
        * s["0/enabled/input_norm"]["mean"]
        * s["0/enabled/branch_balance"]["mean"]
        * s["0/enabled/gate_retention"]["mean"]
        * s["0/enabled/gate_peakiness"]["mean"]
        * s["0/enabled/up_peakiness"]["mean"]
        * math.sqrt(s["0/enabled/gate_up_align"]["mean"])
    )
    assert reconstructed_gain == pytest.approx(s["0/enabled/gain"]["mean"], rel=1e-5)
    assert 0.0 <= s["0/enabled/gate_pos_energy"]["mean"] <= 1.0
    assert 0.0 <= s["0/enabled/gate_up_align"]["mean"] <= 1.0
    assert 0.0 <= s["0/enabled/branch_balance"]["mean"] <= 1.0

    experts = Qwen3MLPExperts(GPTConfig(
        n_embd=4, n_exp=2, use_kappa_swiglu=True, kappa_input="top_logits",
        swiglu_norm_output=normalize_output,
    ), layer_idx=0).eval()
    with torch.no_grad():
        for p in experts.parameters():
            p.uniform_(-0.3, 0.3)
    x_exp = torch.randn(2, 1, 4)
    scores = torch.randn(2, 1)
    mask = torch.tensor([[True], [False]])
    probe_exp = LatentNormProbe(per_expert=True, norm_location="swiglu")
    probe_exp.mode = "enabled"
    with torch.inference_mode():
        probe_exp.install(torch.nn.Sequential(experts))
        try:
            experts(x_exp, selected_gate_scores=scores, valid_score_mask=mask)
        finally:
            probe_exp.remove()
    se = probe_exp.summaries()
    reconstructed_exp_gain = (
        0.5
        * se["0.expert0/enabled/input_norm"]["mean"]
        * se["0.expert0/enabled/branch_balance"]["mean"]
        * se["0.expert0/enabled/gate_retention"]["mean"]
        * se["0.expert0/enabled/gate_peakiness"]["mean"]
        * se["0.expert0/enabled/up_peakiness"]["mean"]
        * math.sqrt(se["0.expert0/enabled/gate_up_align"]["mean"])
    )
    assert reconstructed_exp_gain == pytest.approx(se["0.expert0/enabled/gain"]["mean"], rel=1e-5)


def test_compare_swiglu_reports_identifies_case1_case2_case3(tmp_path, monkeypatch, capsys):
    def make_layer_stats(input_norm, gate_peak, up_peak, gate_ret, gate_pos, align, balance, gu_ratio):
        gain = 0.5 * input_norm * balance * gate_ret * gate_peak * up_peak * math.sqrt(align)
        output_norm = gain * input_norm
        return {
            "input_norm": {"mean": input_norm},
            "output_norm": {"mean": output_norm},
            "gain": {"mean": gain},
            "gate_peakiness": {"mean": gate_peak},
            "up_peakiness": {"mean": up_peak},
            "gate_retention": {"mean": gate_ret},
            "gate_pos_energy": {"mean": gate_pos},
            "gate_up_align": {"mean": align},
            "branch_balance": {"mean": balance},
            "gate_up_ratio": {"mean": gu_ratio},
        }

    base_vals = (80.0, 0.20, 0.20, 0.60, 0.50, 0.25, 0.85, 0.55)
    layers_base = {
        "transformer.h.0.mlp": make_layer_stats(*base_vals),
        "transformer.h.2.mlp.experts": make_layer_stats(*base_vals),
        "transformer.h.3.mlp.experts": make_layer_stats(*base_vals),
    }
    layers_target = {
        # Case 1: smaller input, higher gate_peakiness & up_peakiness
        "transformer.h.0.mlp": make_layer_stats(78.0, 0.24, 0.22, 0.60, 0.50, 0.25, 0.85, 0.55),
        # Case 2: smaller input, higher gate_retention & alignment
        "transformer.h.2.mlp.experts": make_layer_stats(78.0, 0.20, 0.20, 0.66, 0.60, 0.36, 0.85, 0.55),
        # Case 3: smaller input, higher branch_balance
        "transformer.h.3.mlp.experts": make_layer_stats(78.0, 0.20, 0.20, 0.60, 0.50, 0.25, 0.98, 0.85),
    }

    def build_report(mode, layer_map):
        stats = {}
        layer_kappa_enabled = {}
        for layer, metrics in layer_map.items():
            layer_kappa_enabled[layer] = (mode != "baseline")
            if layer.endswith(".experts"):
                layer_kappa_enabled[f"{layer}.expert0"] = (mode != "baseline")
            for metric, val in metrics.items():
                stats[f"{layer}/{mode}/{metric}"] = val
        return {
            "norm_location": "swiglu",
            "modes": [mode],
            "layer_kappa_enabled": layer_kappa_enabled,
            "statistics": stats,
            "expert_summary": {},
        }

    base_path = tmp_path / "base.json"
    target_path = tmp_path / "kappa.json"
    out_path = tmp_path / "cmp.json"
    base_path.write_text(json.dumps(build_report("baseline", layers_base)))
    target_path.write_text(json.dumps(build_report("enabled", layers_target)))

    args = SimpleNamespace(
        compare_json=[base_path, target_path],
        compare_modes=None,
        output=out_path,
    )
    monkeypatch.setattr(check_kappa_latent_norms, "parse_args", lambda: args)
    check_kappa_latent_norms.main()

    cmp_data = json.loads(out_path.read_text())
    by_layer = {row["layer"]: row for row in cmp_data["layers"]}
    assert list(by_layer) == [
        "transformer.h.0.mlp",
        "transformer.h.2.mlp.experts",
        "transformer.h.3.mlp.experts",
    ]
    assert by_layer["transformer.h.0.mlp"]["dominant"] == "case1"
    assert by_layer["transformer.h.2.mlp.experts"]["dominant"] == "case2"
    assert by_layer["transformer.h.3.mlp.experts"]["dominant"] == "case3"
    out = capsys.readouterr().out
    assert "case1 (100%)" in out
    assert "case2 (100%)" in out
    assert "case3 (100%)" in out


def test_logit_calibration_probe_matches_exact_gpt_logits_and_ignores_masked_targets():
    from nanochat.gpt import GPT

    torch.manual_seed(0)
    config = GPTConfig(
        sequence_len=8, vocab_size=19, n_layer=2, n_head=2, n_kv_head=2, n_embd=32,
        n_exp=2, moe_top_k=1, moe_start_layer=1, use_kappa_swiglu=False,
        use_aux_loss=False, use_router_z_loss=False, router_tie_noise_steps=0,
    )
    model = GPT(config).eval()
    model.init_weights()
    with torch.no_grad():
        model.lm_head.weight.normal_(0.0, 0.5)

    inputs = torch.randint(0, config.vocab_size, (2, 4))
    targets = torch.randint(0, config.vocab_size, (2, 4))
    targets[0, -1] = -1

    temps = check_kappa_latent_norms.parse_temperatures("0.5, 1.5")
    assert temps == [0.5, 1.0, 1.5]

    probe = LatentNormProbe()
    logit_probe = check_kappa_latent_norms.LogitCalibrationProbe(temperatures=temps, chunk_tokens=3)
    with torch.inference_mode():
        full_logits = model(inputs).float()
        valid = targets != -1
        valid_logits = full_logits[valid]
        valid_targets = targets[valid]
        expected_std = valid_logits.std(dim=-1, unbiased=False).mean().item()
        expected_log_probs = torch.nn.functional.log_softmax(valid_logits, dim=-1)
        expected_probs = expected_log_probs.exp()
        expected_entropy = (-(expected_probs * expected_log_probs).sum(dim=-1)).mean().item()
        expected_top1 = expected_probs.max(dim=-1).values.mean().item()
        expected_nlls = {
            f"{t:g}": torch.nn.functional.cross_entropy(valid_logits / t, valid_targets).item()
            for t in temps
        }

        probe.install(model)
        logit_probe.install(model)
        try:
            probe.mode = "baseline"
            _, losses = model(inputs, targets)
            probe.observe("model", "baseline/nll", losses["ntp_loss"])
            logit_probe.observe_batch(model, targets, probe, "baseline")
        finally:
            logit_probe.remove()
            probe.remove()

    summaries = probe.summaries()
    cal = check_kappa_latent_norms.summarize_logit_calibration(
        summaries, ("baseline",), temps, logit_probe=logit_probe
    )["baseline"]
    assert cal["logit_std"] == pytest.approx(expected_std, rel=1e-5)
    assert cal["entropy"] == pytest.approx(expected_entropy, rel=1e-5)
    assert cal["top1_prob"] == pytest.approx(expected_top1, rel=1e-5)
    assert cal["nll_at_1"] == pytest.approx(expected_nlls["1"], rel=1e-5)
    assert cal["nll_at_1"] == pytest.approx(summaries["model/baseline/nll"]["mean"], rel=1e-5)
    for t_str, expected_val in expected_nlls.items():
        assert cal["nll_by_temp"][t_str] == pytest.approx(expected_val, rel=1e-5)
    assert cal["best_grid_nll"] == pytest.approx(min(expected_nlls.values()), rel=1e-5)
    assert cal["optimal_nll"] <= cal["best_grid_nll"] + 1e-12
    assert cal["pre_head_norm"] > 0
    assert 0.0 < cal["pre_head_peakiness"] <= 1.0
    assert 0.0 <= cal["pre_head_anisotropy"] <= 1.0
    assert 1.0 <= cal["pre_head_eff_rank"] <= config.n_embd
    assert 0.0 < cal["pre_head_top1_var_frac"] <= 1.0
    assert cal["raw_logit_std"] == pytest.approx(cal["lm_head_row_rms"] * cal["head_alignment_gain"], rel=1e-5)
    assert not model.transformer.h[-1]._forward_hooks


def test_compare_swiglu_reports_includes_logit_calibration(tmp_path, monkeypatch, capsys):
    def make_report(mode, entropy, logit_std, top1, nll, opt_t):
        layer = "transformer.h.0.mlp"
        return {
            "norm_location": "swiglu",
            "modes": [mode],
            "layer_kappa_enabled": {layer: (mode != "baseline")},
            "statistics": {
                f"{layer}/{mode}/{m}": {"mean": v}
                for m, v in (
                    ("input_norm", 80.0), ("output_norm", 24.0), ("gain", 0.3),
                    ("gate_peakiness", 0.2), ("up_peakiness", 0.2), ("gate_retention", 0.6),
                    ("gate_pos_energy", 0.5), ("gate_up_align", 0.25), ("branch_balance", 0.9),
                    ("gate_up_ratio", 0.8),
                )
            },
            "expert_summary": {},
            "logit_calibration": {
                mode: {
                    "entropy": entropy,
                    "logit_std": logit_std,
                    "top1_prob": top1,
                    "nll_at_1": nll,
                    "optimal_temp": opt_t,
                    "optimal_nll": nll - 0.01,
                    "delta_nll_optimal": -0.01,
                }
            },
        }

    base_path = tmp_path / "base.json"
    target_path = tmp_path / "kappa.json"
    out_path = tmp_path / "cmp.json"
    base_path.write_text(json.dumps(make_report("baseline", 2.5, 3.0, 0.45, 2.80, 1.00)))
    target_path.write_text(json.dumps(make_report("enabled", 2.7, 2.8, 0.40, 2.78, 0.92)))

    args = SimpleNamespace(compare_json=[base_path, target_path], compare_modes=None, output=out_path)
    monkeypatch.setattr(check_kappa_latent_norms, "parse_args", lambda: args)
    check_kappa_latent_norms.main()

    cmp_data = json.loads(out_path.read_text())
    assert cmp_data["logit_comparison"]["entropy"]["diff"] == pytest.approx(0.2)
    assert cmp_data["logit_comparison"]["optimal_temp"]["diff"] == pytest.approx(-0.08)
    out = capsys.readouterr().out
    assert "Logit calibration comparison (baseline -> enabled):" in out
    assert "optimal_temp | 1 | 0.92" in out