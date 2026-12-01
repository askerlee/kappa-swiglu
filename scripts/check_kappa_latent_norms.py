"""Measure token-wise MLP latent norms with or without trained kappa SwiGLU.

Run with the same checkpoint and validation data used for base evaluation:
    python -m scripts.check_kappa_latent_norms --model-tag d24 --eval-tokens 65536
    torchrun --nproc_per_node=8 -m scripts.check_kappa_latent_norms --model-tag d24
    python -m scripts.check_kappa_latent_norms --compare-json baseline.json kappa.json

CV (population std / mean) measures relative norm spread; smaller is more uniform.
Local pairs hold each layer's input and routing fixed. Full-model pairs also
include upstream activation and routing changes. Expert outputs are measured
before routing weights and aggregation; padding slots are excluded. This is an
inference ablation of one trained checkpoint, not a comparison of training runs.
Non-kappa layers are included. Checkpoints without kappa run one baseline pass.
By default, input/output refer to the MLP boundaries. --norm-location swiglu
measures input [gate_proj(x), up_proj(x)] and output activation(gate) * up
before any swiglu_norm_output RMSNorm and before the down-projection, and
records an exact multiplicative gain decomposition into Case 1
(sparsity/peakiness), Case 2 (positive-gate retention and gate-up alignment),
and Case 3 (branch balance). The input norm combines both branches.
The checkpoint's unweighted zero-sum kappa penalties are computed once,
independently of the evaluation data and whether training used the penalty.
"""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
from types import MethodType

import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanochat.checkpoint_manager import load_model
from nanochat.common import COMPUTE_DTYPE, autodetect_device_type, compute_cleanup, compute_init, print0
from nanochat.gpt import Qwen3MLP, Qwen3MLPExperts, norm
from scripts.eval_kappa_effect import build_loader


class ScalarStats:
    def __init__(self):
        self.count = 0
        self.nonfinite = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.minimum = None
        self.maximum = None

    def observe(self, values):
        values = values.detach().reshape(-1).to(device="cpu", dtype=torch.float64)
        finite = torch.isfinite(values)
        self.nonfinite += int((~finite).sum())
        values = values[finite]
        if values.numel() == 0:
            return
        variance, mean = torch.var_mean(values, unbiased=False)
        other = ScalarStats()
        other.count = values.numel()
        other.mean = mean.item()
        other.m2 = variance.item() * other.count
        other.minimum = values.min().item()
        other.maximum = values.max().item()
        self.merge(other)

    def merge(self, other):
        self.nonfinite += other.nonfinite
        if other.count == 0:
            return
        total = self.count + other.count
        delta = other.mean - self.mean
        self.m2 += other.m2 + delta * delta * self.count * other.count / total
        self.mean += delta * other.count / total
        self.count = total
        self.minimum = other.minimum if self.minimum is None else min(self.minimum, other.minimum)
        self.maximum = other.maximum if self.maximum is None else max(self.maximum, other.maximum)

    def summary(self):
        std = math.sqrt(max(0.0, self.m2 / self.count)) if self.count else None
        return dict(
            count=self.count,
            nonfinite=self.nonfinite,
            mean=self.mean if self.count else None,
            std=std,
            cv=std / self.mean if self.count and self.mean > 0 else None,
            min=self.minimum,
            max=self.maximum,
        )


SWIGLU_DECOMPOSITION_METRICS = (
    "gate_peakiness",
    "up_peakiness",
    "gate_retention",
    "gate_pos_energy",
    "gate_up_align",
    "branch_balance",
    "gate_up_ratio",
)

DEFAULT_LOGIT_TEMPERATURES = (0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3)
LOGIT_SOFTCAP = 15.0


def parse_temperatures(spec):
    if spec is None:
        return list(DEFAULT_LOGIT_TEMPERATURES)
    temps = []
    for item in str(spec).split(","):
        item = item.strip()
        if not item:
            continue
        value = float(item)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Temperatures must be finite positive numbers, got {item!r}")
        temps.append(value)
    if not temps:
        raise ValueError("At least one temperature must be provided")
    if not any(math.isclose(t, 1.0, rel_tol=0.0, abs_tol=1e-9) for t in temps):
        temps.append(1.0)
    return sorted(set(temps))


def _temp_key(temp):
    return f"nll_T{temp:g}"


class HiddenGeometryStats:
    def __init__(self):
        self.count = 0
        self.unit_sum = None
        self.sum_h = None
        self.sum_hh = None

    def observe(self, hidden):
        h = hidden.detach().float()
        if h.numel() == 0:
            return
        n = h.size(0)
        h_norm = h.norm(dim=-1, keepdim=True)
        nonzero = h_norm.squeeze(-1) > 0
        unit_sum = (h[nonzero] / h_norm[nonzero]).sum(dim=0).to(device="cpu", dtype=torch.float64) if nonzero.any() else torch.zeros(h.size(-1), dtype=torch.float64)
        sum_h = h.sum(dim=0).to(device="cpu", dtype=torch.float64)
        sum_hh = (h.transpose(0, 1) @ h).to(device="cpu", dtype=torch.float64)
        self.count += n
        if self.unit_sum is None:
            self.unit_sum = unit_sum
            self.sum_h = sum_h
            self.sum_hh = sum_hh
        else:
            self.unit_sum += unit_sum
            self.sum_h += sum_h
            self.sum_hh += sum_hh

    def merge(self, other):
        if other.count == 0:
            return
        self.count += other.count
        if self.unit_sum is None:
            self.unit_sum = other.unit_sum.clone()
            self.sum_h = other.sum_h.clone()
            self.sum_hh = other.sum_hh.clone()
        else:
            self.unit_sum += other.unit_sum
            self.sum_h += other.sum_h
            self.sum_hh += other.sum_hh

    def summary(self):
        if self.count == 0 or self.sum_h is None:
            return dict(anisotropy=None, eff_rank=None, top1_var_frac=None)
        mean_unit = self.unit_sum / self.count
        anisotropy = float(mean_unit.square().sum().item())
        mean_h = self.sum_h / self.count
        cov = self.sum_hh / self.count - torch.outer(mean_h, mean_h)
        cov = 0.5 * (cov + cov.transpose(0, 1))
        eigvals = torch.linalg.eigvalsh(cov).clamp_min(0.0)
        total_var = float(eigvals.sum().item())
        if total_var <= 0:
            return dict(anisotropy=anisotropy, eff_rank=None, top1_var_frac=None)
        probs = eigvals / total_var
        pos = probs > 0
        eff_rank = float(math.exp(-(probs[pos] * probs[pos].log()).sum().item()))
        top1_var_frac = float(probs[-1].item())
        return dict(anisotropy=anisotropy, eff_rank=eff_rank, top1_var_frac=top1_var_frac)


class LogitCalibrationProbe:
    def __init__(self, temperatures=None, chunk_tokens=512):
        self.temperatures = list(DEFAULT_LOGIT_TEMPERATURES if temperatures is None else temperatures)
        self.chunk_tokens = max(1, int(chunk_tokens))
        self.handle = None
        self.last_hidden = None
        self.lm_head_row_rms = None
        self.lm_head_row_norm_mean = None
        self.hidden_geometry = {}

    def install(self, model):
        transformer = getattr(model, "transformer", None)
        blocks = getattr(transformer, "h", None)
        if blocks is None or len(blocks) == 0 or not hasattr(model, "lm_head"):
            raise RuntimeError("--check-logits requires a model with transformer.h and lm_head")
        vocab_size = int(getattr(model.config, "vocab_size", model.lm_head.weight.size(0)))
        row_norms_sq = model.lm_head.weight[:vocab_size].detach().float().square().sum(dim=-1)
        self.lm_head_row_rms = float(row_norms_sq.mean().sqrt().item())
        self.lm_head_row_norm_mean = float(row_norms_sq.sqrt().mean().item())

        def hook(module, args, output):
            self.last_hidden = output.detach()

        self.handle = blocks[-1].register_forward_hook(hook)

    def remove(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
        self.last_hidden = None

    def geometry_summaries(self):
        if dist.is_initialized():
            parts = [None] * dist.get_world_size()
            dist.all_gather_object(parts, self.hidden_geometry)
            merged = {}
            for part in parts:
                for mode, stats in part.items():
                    merged.setdefault(mode, HiddenGeometryStats()).merge(stats)
        else:
            merged = self.hidden_geometry
        return {mode: stats.summary() for mode, stats in merged.items()}

    @torch.inference_mode()
    def observe_batch(self, model, targets, probe, mode):
        if self.last_hidden is None:
            raise RuntimeError("LogitCalibrationProbe did not capture final block hidden states")
        raw_hidden = self.last_hidden
        hidden = norm(raw_hidden)
        self.last_hidden = None
        vocab_size = int(getattr(model.config, "vocab_size", model.lm_head.weight.size(0)))
        raw_flat = raw_hidden.reshape(-1, raw_hidden.size(-1))
        hidden_flat = hidden.reshape(-1, hidden.size(-1))
        targets_flat = targets.reshape(-1) if targets is not None else None
        num_tokens = hidden_flat.size(0)
        geom = self.hidden_geometry.setdefault(mode, HiddenGeometryStats())
        for start in range(0, num_tokens, self.chunk_tokens):
            end = min(start + self.chunk_tokens, num_tokens)
            if targets_flat is not None:
                chunk_targets = targets_flat[start:end]
                valid = chunk_targets.ne(-1)
                if not valid.any():
                    continue
                chunk_raw = raw_flat[start:end][valid]
                chunk_hidden = hidden_flat[start:end][valid]
                chunk_targets = chunk_targets[valid]
            else:
                chunk_raw = raw_flat[start:end]
                chunk_hidden = hidden_flat[start:end]
                chunk_targets = None
            raw_sq = chunk_raw.float().square()
            raw_l2_sq = raw_sq.sum(dim=-1)
            raw_l2 = raw_l2_sq.sqrt()
            probe.observe("model", f"{mode}/pre_head_norm", raw_l2)
            nz = raw_l2_sq > 0
            if nz.any():
                probe.observe("model", f"{mode}/pre_head_peakiness", raw_sq[nz].square().sum(dim=-1).pow(0.25) / raw_l2[nz])
            geom.observe(chunk_hidden)

            raw_logits = model.lm_head(chunk_hidden)[:, :vocab_size].float()
            raw_logit_std = raw_logits.std(dim=-1, unbiased=False)
            probe.observe("model", f"{mode}/raw_logit_std", raw_logit_std)
            if self.lm_head_row_rms and self.lm_head_row_rms > 0:
                probe.observe("model", f"{mode}/head_alignment_gain", raw_logit_std / self.lm_head_row_rms)
            logits = LOGIT_SOFTCAP * torch.tanh(raw_logits / LOGIT_SOFTCAP)
            probe.observe("model", f"{mode}/logit_std", logits.std(dim=-1, unbiased=False))
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            probe.observe("model", f"{mode}/logit_entropy", -(probs * log_probs).sum(dim=-1))
            probe.observe("model", f"{mode}/logit_top1_prob", probs.max(dim=-1).values)
            if chunk_targets is not None:
                for temp in self.temperatures:
                    nll = F.cross_entropy(logits / temp, chunk_targets, reduction="none")
                    probe.observe("model", f"{mode}/{_temp_key(temp)}", nll)


def _parabolic_minimum(temps, nlls, best_idx):
    if best_idx <= 0 or best_idx >= len(temps) - 1:
        return temps[best_idx], nlls[best_idx]
    x0, x1, x2 = temps[best_idx - 1], temps[best_idx], temps[best_idx + 1]
    y0, y1, y2 = nlls[best_idx - 1], nlls[best_idx], nlls[best_idx + 1]
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    if abs(denom) < 1e-15:
        return x1, y1
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
    b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
    c = (x1 * x2 * (x1 - x2) * y0 + x2 * x0 * (x2 - x0) * y1 + x0 * x1 * (x0 - x1) * y2) / denom
    if a <= 0:
        return x1, y1
    x_opt = -b / (2.0 * a)
    if not (x0 <= x_opt <= x2):
        return x1, y1
    y_opt = a * x_opt * x_opt + b * x_opt + c
    if not math.isfinite(y_opt) or y_opt > y1:
        return x1, y1
    return x_opt, y_opt


def summarize_logit_calibration(summaries, modes, temperatures, logit_probe=None):
    geometry = logit_probe.geometry_summaries() if logit_probe is not None else {}
    lm_head_row_rms = logit_probe.lm_head_row_rms if logit_probe is not None else None
    lm_head_row_norm_mean = logit_probe.lm_head_row_norm_mean if logit_probe is not None else None
    result = {}
    for mode in modes:
        entropy_key = f"model/{mode}/logit_entropy"
        if entropy_key not in summaries:
            continue
        nll_by_temp = {}
        valid_temps = []
        valid_nlls = []
        for temp in temperatures:
            key = f"model/{mode}/{_temp_key(temp)}"
            if key in summaries and summaries[key]["mean"] is not None:
                nll_val = summaries[key]["mean"]
                nll_by_temp[f"{temp:g}"] = nll_val
                valid_temps.append(temp)
                valid_nlls.append(nll_val)
        nll_at_1 = nll_by_temp.get("1")
        best_grid_temp = None
        best_grid_nll = None
        opt_temp = None
        opt_nll = None
        if valid_nlls:
            best_idx = min(range(len(valid_nlls)), key=lambda i: valid_nlls[i])
            best_grid_temp = valid_temps[best_idx]
            best_grid_nll = valid_nlls[best_idx]
            opt_temp, opt_nll = _parabolic_minimum(valid_temps, valid_nlls, best_idx)
        pre_norm_stats = summaries.get(f"model/{mode}/pre_head_norm") or {}
        pre_peak_stats = summaries.get(f"model/{mode}/pre_head_peakiness") or {}
        raw_std_stats = summaries.get(f"model/{mode}/raw_logit_std") or {}
        head_gain_stats = summaries.get(f"model/{mode}/head_alignment_gain") or {}
        geom_stats = geometry.get(mode) or {}
        result[mode] = dict(
            pre_head_norm=pre_norm_stats.get("mean"),
            pre_head_norm_cv=pre_norm_stats.get("cv"),
            pre_head_peakiness=pre_peak_stats.get("mean"),
            pre_head_anisotropy=geom_stats.get("anisotropy"),
            pre_head_eff_rank=geom_stats.get("eff_rank"),
            pre_head_top1_var_frac=geom_stats.get("top1_var_frac"),
            lm_head_row_rms=lm_head_row_rms,
            lm_head_row_norm_mean=lm_head_row_norm_mean,
            head_alignment_gain=head_gain_stats.get("mean"),
            raw_logit_std=raw_std_stats.get("mean"),
            entropy=summaries[entropy_key]["mean"],
            entropy_std=summaries[entropy_key]["std"],
            logit_std=summaries[f"model/{mode}/logit_std"]["mean"],
            top1_prob=summaries[f"model/{mode}/logit_top1_prob"]["mean"],
            nll_at_1=nll_at_1,
            best_grid_temp=best_grid_temp,
            best_grid_nll=best_grid_nll,
            optimal_temp=opt_temp,
            optimal_nll=opt_nll,
            delta_nll_grid=None if (best_grid_nll is None or nll_at_1 is None) else best_grid_nll - nll_at_1,
            delta_nll_optimal=None if (opt_nll is None or nll_at_1 is None) else opt_nll - nll_at_1,
            nll_by_temp=nll_by_temp,
        )
    return result


def print_logit_calibration(calibration):
    if not calibration:
        return
    print0("Pre-head final-layer activations & head projection (raw_logit_std = lm_head_row_rms * head_alignment_gain):")
    print0("Mode | pre_norm (CV) | pre_peak | aniso | eff_rank | top1_var | head_rms | head_align | raw_std")
    for mode, stats in calibration.items():
        print0(
            f"{mode} | {format_number(stats.get('pre_head_norm'))} ({format_number(stats.get('pre_head_norm_cv'))}) | "
            f"{format_number(stats.get('pre_head_peakiness'))} | {format_number(stats.get('pre_head_anisotropy'))} | "
            f"{format_number(stats.get('pre_head_eff_rank'))} | {format_number(stats.get('pre_head_top1_var_frac'))} | "
            f"{format_number(stats.get('lm_head_row_rms'))} | {format_number(stats.get('head_alignment_gain'))} | "
            f"{format_number(stats.get('raw_logit_std'))}"
        )
    print0("Logit distribution & temperature calibration (lower NLL is better; opt_T < 1 means smoother/under-confident, opt_T > 1 means sharper/over-confident):")
    print0("Mode | entropy | logit_std | top1_prob | NLL(T=1) | best_T | opt_T | dNLL(opt)")
    for mode, stats in calibration.items():
        dnll = "n/a" if stats["delta_nll_optimal"] is None else f"{stats['delta_nll_optimal']:+.5f}"
        print0(
            f"{mode} | {format_number(stats['entropy'])} | {format_number(stats['logit_std'])} | "
            f"{format_number(stats['top1_prob'])} | {format_number(stats['nll_at_1'])} | "
            f"{format_number(stats['best_grid_temp'])} | {format_number(stats['optimal_temp'])} | {dnll}"
        )
        if stats["nll_by_temp"]:
            curve = ", ".join(f"T={t}:{format_number(v)}" for t, v in stats["nll_by_temp"].items())
            print0(f"  {mode} NLL(T): {curve}")


class LatentNormProbe:
    def __init__(self, per_expert=False, norm_location="mlp"):
        if norm_location not in {"mlp", "swiglu"}:
            raise ValueError(f"Unsupported norm location: {norm_location!r}")
        self.per_expert = per_expert
        self.norm_location = norm_location
        self.mode = "enabled"
        self.stats = {}
        self.handles = []
        self.layer_kappa_enabled = {}
        self.activations = {}
        self.patched_methods = []

    def capture_gate_stats(self, owner, gate_raw):
        values = self.activations.setdefault(owner, {})
        gate_f = gate_raw.detach().float()
        values["gate_l2_sq"] = gate_f.square().sum(dim=-1)
        values["gate_pos_l2_sq"] = gate_f.clamp_min(0).square().sum(dim=-1)

    def capture_up_stats(self, owner, up):
        values = self.activations.setdefault(owner, {})
        up_sq = up.detach().float().square()
        values["up_l2_sq"] = up_sq.sum(dim=-1)
        values["up_l4_4"] = up_sq.square().sum(dim=-1)

    def capture_activated_gate_stats(self, owner, activated_gate):
        values = self.activations.setdefault(owner, {})
        act_sq = activated_gate.detach().float().square()
        values["act_l2_sq"] = act_sq.sum(dim=-1)
        values["act_l4_4"] = act_sq.square().sum(dim=-1)

    def install_swiglu_capture(self, module):
        if isinstance(module, Qwen3MLPExperts):
            if module.bilinear_mlp_moe:
                raise ValueError("SwiGLU norms require SwiGLU experts, not bilinear_mlp_moe")
            for method_name in ("_apply_gate_activation", "_apply_kappa_slope_scaled_activation"):
                original = getattr(module, method_name)
                previous = module.__dict__.get(method_name)
                self.patched_methods.append((module, method_name, previous))

                def capture(current, gate_raw, *args, original=original, **kwargs):
                    activated = original(gate_raw, *args, **kwargs)
                    self.capture_gate_stats(current, gate_raw)
                    self.activations[current]["activated_gate"] = activated.detach()
                    return activated

                setattr(module, method_name, MethodType(capture, module))
        else:
            def gate_hook(current, args, output):
                gate_raw = output.detach()
                self.capture_gate_stats(module, gate_raw)
                if module.kappa_swiglu_enabled:
                    kappa_slot = module.kappa_phase if module.separate_base_sft_kappa else 0
                    if module.training:
                        slope_scales = module._compute_kappa_slope_scales(
                            module._materialize_kappa_bias(kappa_slot)
                        )
                    else:
                        slope_scales = module._materialize_kappa_slope_scales_for_eval(
                            gate_raw.dtype,
                            gate_raw.device,
                            kappa_slot,
                        )
                    activated = gate_raw * torch.sigmoid(
                        gate_raw * slope_scales.to(dtype=gate_raw.dtype)
                    )
                else:
                    activated = module.act_fn(gate_raw)
                self.capture_activated_gate_stats(module, activated)
                self.activations[module]["activated_gate"] = activated

            def up_hook(current, args, output):
                up = output.detach()
                self.capture_up_stats(module, up)
                self.activations[module]["up"] = up

            self.handles.append(module.gate_proj.register_forward_hook(gate_hook))
            self.handles.append(module.c_fc.register_forward_hook(up_hook))

    def measurement(self, module, inputs, output):
        if self.norm_location == "mlp":
            return inputs.float().norm(dim=-1), output, {}
        values = self.activations.pop(module)
        if isinstance(module, Qwen3MLPExperts):
            up = torch.bmm(inputs, module.c_fc)
            up_sq = up.detach().float().square()
            values["up_l2_sq"] = up_sq.sum(dim=-1)
            values["up_l4_4"] = up_sq.square().sum(dim=-1)
            activated_gate = values["activated_gate"]
            act_sq = activated_gate.detach().float().square()
            values["act_l2_sq"] = act_sq.sum(dim=-1)
            values["act_l4_4"] = act_sq.square().sum(dim=-1)
            output = activated_gate * up
        else:
            output = values["activated_gate"] * values["up"]
        input_l2_sq = values["gate_l2_sq"] + values["up_l2_sq"]
        return input_l2_sq.sqrt(), output, values

    def observe(self, name, metric, values):
        key = f"{name}/{metric}"
        self.stats.setdefault(key, ScalarStats()).observe(values)

    def observe_swiglu_decomposition(self, group, group_mask, output_norm, extras):
        gate_l2_sq = extras["gate_l2_sq"]
        gate_pos_l2_sq = extras["gate_pos_l2_sq"]
        act_l2_sq = extras["act_l2_sq"]
        act_l4_4 = extras["act_l4_4"]
        up_l2_sq = extras["up_l2_sq"]
        up_l4_4 = extras["up_l4_4"]
        output_l2_sq = output_norm.square()

        nz_gate = group_mask & (gate_l2_sq > 0)
        nz_act = group_mask & (act_l2_sq > 0)
        nz_up = group_mask & (up_l2_sq > 0)
        nz_input = group_mask & ((gate_l2_sq + up_l2_sq) > 0)
        nz_align = group_mask & (act_l4_4 > 0) & (up_l4_4 > 0)

        self.observe(group, f"{self.mode}/gate_peakiness", act_l4_4[nz_act].pow(0.25) / act_l2_sq[nz_act].sqrt())
        self.observe(group, f"{self.mode}/up_peakiness", up_l4_4[nz_up].pow(0.25) / up_l2_sq[nz_up].sqrt())
        self.observe(group, f"{self.mode}/gate_retention", (act_l2_sq[nz_gate] / gate_l2_sq[nz_gate]).sqrt())
        self.observe(group, f"{self.mode}/gate_pos_energy", gate_pos_l2_sq[nz_gate] / gate_l2_sq[nz_gate])
        align = (output_l2_sq[nz_align] / (act_l4_4[nz_align] * up_l4_4[nz_align]).sqrt()).clamp(0.0, 1.0)
        self.observe(group, f"{self.mode}/gate_up_align", align)
        balance = (2.0 * (gate_l2_sq[nz_input] * up_l2_sq[nz_input]).sqrt() / (gate_l2_sq[nz_input] + up_l2_sq[nz_input])).clamp(0.0, 1.0)
        self.observe(group, f"{self.mode}/branch_balance", balance)
        self.observe(group, f"{self.mode}/gate_up_ratio", (gate_l2_sq[nz_up] / up_l2_sq[nz_up]).sqrt())

    @torch.inference_mode()
    def hook(self, name, module, args, kwargs, output):
        inputs = args[0]
        is_expert = isinstance(module, Qwen3MLPExperts)
        mask_name = "valid_score_mask" if is_expert else "valid_token_mask"
        mask = kwargs.get(mask_name)
        if mask is None:
            if is_expert:
                raise RuntimeError("Expert validity mask is required to exclude dispatch padding")
            mask = torch.ones(inputs.shape[:-1], dtype=torch.bool, device=inputs.device)
        mask = torch.broadcast_to(mask.bool(), inputs.shape[:-1])
        input_norm, output, extras = self.measurement(module, inputs, output)
        output_norm = output.float().norm(dim=-1)
        groups = [(name, mask)]
        if is_expert and self.per_expert:
            for expert_idx in range(inputs.size(0)):
                expert_mask = torch.zeros_like(mask)
                expert_mask[expert_idx] = mask[expert_idx]
                groups.append((f"{name}.expert{expert_idx}", expert_mask))
        for group, group_mask in groups:
            self.layer_kappa_enabled[group] = self.layer_kappa_enabled.get(name, module.kappa_swiglu_enabled)
            self.observe(group, f"{self.mode}/input_norm", input_norm[group_mask])
            self.observe(group, f"{self.mode}/output_norm", output_norm[group_mask])
            nonzero_input = group_mask & (input_norm > 0)
            self.observe(group, f"{self.mode}/gain", output_norm[nonzero_input] / input_norm[nonzero_input])
            if extras:
                self.observe_swiglu_decomposition(group, group_mask, output_norm, extras)
        if self.mode != "enabled" or not module.kappa_swiglu_enabled:
            return
        previous = module.kappa_swiglu_enabled
        try:
            module.set_kappa_swiglu_enabled(False)
            baseline = module.forward(*args, **kwargs)
            _, baseline, _ = self.measurement(module, inputs, baseline)
        finally:
            module.set_kappa_swiglu_enabled(previous)
        baseline_norm = baseline.float().norm(dim=-1)
        valid_direction = (output_norm > 0) & (baseline_norm > 0)
        tiny = torch.finfo(torch.float32).tiny
        cosine = torch.nn.functional.cosine_similarity(output.float(), baseline.float(), dim=-1, eps=tiny)
        for group, group_mask in groups:
            self.observe(group, "local_disabled/output_norm", baseline_norm[group_mask])
            nonzero_input = group_mask & (input_norm > 0)
            self.observe(group, "local_enabled/gain", output_norm[nonzero_input] / input_norm[nonzero_input])
            self.observe(group, "local_disabled/gain", baseline_norm[nonzero_input] / input_norm[nonzero_input])
            self.observe(group, "local/output_cosine", cosine[group_mask & valid_direction])
            self.observe(group, "local/zero_direction_pairs", (~valid_direction[group_mask]).float())

    def install(self, model):
        names = []
        for name, module in model.named_modules():
            if not isinstance(module, (Qwen3MLP, Qwen3MLPExperts)):
                continue
            if self.norm_location == "swiglu":
                self.install_swiglu_capture(module)
            self.layer_kappa_enabled[name] = module.kappa_swiglu_enabled
            def callback(current, args, kwargs, output, name=name):
                self.hook(name, current, args, kwargs, output)
            self.handles.append(module.register_forward_hook(callback, with_kwargs=True))
            names.append(name)
        return names

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for module, method_name, previous in reversed(self.patched_methods):
            if previous is None:
                delattr(module, method_name)
            else:
                setattr(module, method_name, previous)
        self.patched_methods.clear()
        self.activations.clear()

    def summaries(self):
        if dist.is_initialized():
            parts = [None] * dist.get_world_size()
            dist.all_gather_object(parts, self.stats)
            merged = {}
            for part in parts:
                for key, stats in part.items():
                    merged.setdefault(key, ScalarStats()).merge(stats)
        else:
            merged = self.stats
        return {key: stats.summary() for key, stats in sorted(merged.items())}


def format_number(value):
    return "n/a" if value is None else f"{value:.5g}"


def summarize_experts(names, summaries):
    grouped = {}
    for key, stats in summaries.items():
        group, metric = key.split("/", 1)
        layer, separator, expert_idx = group.rpartition(".expert")
        if separator and expert_idx.isdigit() and layer in names:
            grouped.setdefault(f"{layer}/{metric}", []).append(stats)
    result = {}
    for key, experts in sorted(grouped.items()):
        aggregate = {
            "expert_count": len(experts),
            "observed_experts": sum(expert["count"] > 0 for expert in experts),
        }
        for field in ("mean", "std", "cv"):
            values = [expert[field] for expert in experts if expert[field] is not None]
            stats = ScalarStats()
            stats.observe(torch.tensor(values, dtype=torch.float64))
            aggregate[field] = stats.summary()
        result[key] = aggregate
    return result


def print_comparisons(names, summaries, expert_summaries=None, norm_location="mlp"):
    expert_summaries = expert_summaries or {}

    def comparison_stats(key):
        if key in expert_summaries:
            return {field: expert_summaries[key][field]["mean"] for field in ("mean", "std", "cv")}
        return summaries[key]

    print0("CV: lower means more uniform across tokens/valid expert assignments.")
    if norm_location == "swiglu":
        print0("SwiGLU norms: input=[gate_proj(x), up_proj(x)], output=activated gate * up (before any swiglu_norm_output RMSNorm and down-projection).")
    else:
        print0("Norms are at the MLP input and final projected output, not internal SwiGLU boundaries.")
    print0("MoE: each column is mean +/- population std across observed experts (equal weight).")
    print0("The std/CV columns summarize within-expert token variation; empty experts are excluded.")
    print0("Layer | mode | metric | mean | std | CV")
    for name in names:
        modes = ("baseline",) if f"{name}/baseline/input_norm" in summaries else ("disabled", "enabled")
        for mode in modes:
            for metric in ("input_norm", "output_norm", "gain"):
                key = f"{name}/{mode}/{metric}"
                if key in expert_summaries:
                    stats = expert_summaries[key]
                    columns = [
                        f"{format_number(stats[field]['mean'])} +/- {format_number(stats[field]['std'])}"
                        for field in ("mean", "std", "cv")
                    ]
                    print0(
                        f"{name} | {mode} | {metric} | {' | '.join(columns)} | "
                        f"experts {stats['observed_experts']}/{stats['expert_count']}"
                    )
                else:
                    stats = summaries[key]
                    print0(
                        f"{name} | {mode} | {metric} | {format_number(stats['mean'])} | "
                        f"{format_number(stats['std'])} | {format_number(stats['cv'])}"
                    )
        if modes == ("baseline",):
            continue
        has_local_kappa = f"{name}/local_disabled/output_norm" in summaries
        comparisons = [
            ("full input", "disabled/input_norm", "enabled/input_norm"),
            ("full output", "disabled/output_norm", "enabled/output_norm"),
        ]
        if has_local_kappa:
            comparisons = [
                ("local output", "local_disabled/output_norm", "enabled/output_norm"),
                ("local gain", "local_disabled/gain", "local_enabled/gain"),
            ] + comparisons
        else:
            print0(f"  {name}: no local kappa; full-model differences reflect upstream changes only.")
        for label, off_metric, on_metric in comparisons:
            off = comparison_stats(f"{name}/{off_metric}")
            on = comparison_stats(f"{name}/{on_metric}")
            change = 100 * (on["cv"] / off["cv"] - 1) if off["cv"] and on["cv"] is not None else None
            print0(
                f"  {label}: mean off -> on {format_number(off['mean'])} -> {format_number(on['mean'])}; "
                f"CV {format_number(off['cv'])} -> {format_number(on['cv'])}; change (%) {format_number(change)}"
            )
        if has_local_kappa:
            key = f"{name}/local/output_cosine"
            if key in expert_summaries:
                cosine = expert_summaries[key]["mean"]
                print0(f"  Local output cosine: expert mean +/- std={format_number(cosine['mean'])} +/- {format_number(cosine['std'])}")
            else:
                cosine = summaries[key]
                print0(f"  Local output cosine: mean={format_number(cosine['mean'])}, min={format_number(cosine['min'])}")
    print0("Enabled/disabled refer to model-wide kappa. Local comparisons hold inputs/routes fixed.")
    print0("A mean-norm change alone is rescaling, not uniformization (CV is scale invariant).")
    print0("Cosine below 1 means kappa also changes direction, not just output norm.")
    print0("These diagnostics cannot establish that norm uniformization is kappa's only role.")
    if norm_location == "swiglu":
        print_swiglu_decomposition(names, summaries, expert_summaries)


def print_swiglu_decomposition(names, summaries, expert_summaries=None):
    expert_summaries = expert_summaries or {}

    def format_metric(layer, mode, metric):
        key = f"{layer}/{mode}/{metric}"
        if key in expert_summaries:
            stats = expert_summaries[key]["mean"]
            return f"{format_number(stats['mean'])} +/- {format_number(stats['std'])}"
        return format_number(summaries[key]["mean"])

    print0(
        "SwiGLU gain decomposition: gain = 0.5 * input_norm * branch_balance * gate_retention "
        "* gate_peakiness * up_peakiness * sqrt(gate_up_align)"
    )
    print0("  Case 1 (sparsity/peakiness): gate_peak=||a||_4/||a||_2, up_peak=||u||_4/||u||_2")
    print0(
        "  Case 2 (positive gate & alignment): gate_ret=||a||_2/||g||_2, "
        "gate_pos=||g_+||_2^2/||g||_2^2, align=cos(a^2, u^2)"
    )
    print0("  Case 3 (branch balance): balance=2||g||||u||/(||g||^2+||u||^2), g/u=||g||_2/||u||_2")
    print0("Layer | mode | gate_peak | up_peak | gate_ret | gate_pos | align | balance | g/u")
    for name in names:
        modes = ("baseline",) if f"{name}/baseline/gate_peakiness" in summaries else ("disabled", "enabled")
        for mode in modes:
            cols = [format_metric(name, mode, metric) for metric in SWIGLU_DECOMPOSITION_METRICS]
            print0(f"{name} | {mode} | {' | '.join(cols)}")


def _is_per_expert_name(name):
    _, separator, expert_idx = name.rpartition(".expert")
    return bool(separator and expert_idx.isdigit())


def _report_layer_names(report):
    return [
        name for name in report.get("layer_kappa_enabled", {})
        if not _is_per_expert_name(name)
    ]


def _report_metric_mean(report, layer, mode, metric):
    key = f"{layer}/{mode}/{metric}"
    expert_summary = report.get("expert_summary") or {}
    if key in expert_summary:
        return expert_summary[key]["mean"]["mean"]
    return report["statistics"][key]["mean"]


def _resolve_compare_mode(report, explicit_mode):
    modes = report.get("modes") or []
    if explicit_mode is not None:
        if explicit_mode not in modes:
            raise ValueError(f"Mode {explicit_mode!r} not in report modes {modes!r}")
        return explicit_mode
    return "baseline" if "baseline" in modes else modes[0]


def _pct_change(ratio):
    return None if ratio is None else 100.0 * (ratio - 1.0)


def _safe_ratio(num, den):
    if num is None or den is None or num <= 0 or den <= 0:
        return None
    return num / den


def compare_swiglu_reports(baseline_report, target_report, mode_a=None, mode_b=None):
    for label, report in (("baseline", baseline_report), ("target", target_report)):
        if report.get("norm_location") != "swiglu":
            raise ValueError(f"{label} report must have norm_location='swiglu', got {report.get('norm_location')!r}")
    resolved_a = _resolve_compare_mode(baseline_report, mode_a)
    resolved_b = _resolve_compare_mode(target_report, mode_b)
    target_layers = set(_report_layer_names(target_report))
    layers = [layer for layer in _report_layer_names(baseline_report) if layer in target_layers]
    if not layers:
        raise ValueError("No shared layers found between baseline and target reports")

    rows = []
    for layer in layers:
        def ratio(metric):
            return _safe_ratio(
                _report_metric_mean(target_report, layer, resolved_b, metric),
                _report_metric_mean(baseline_report, layer, resolved_a, metric),
            )

        r_input = ratio("input_norm")
        r_output = ratio("output_norm")
        r_gain = ratio("gain")
        r_gate_peak = ratio("gate_peakiness")
        r_up_peak = ratio("up_peakiness")
        r_gate_ret = ratio("gate_retention")
        r_gate_pos = ratio("gate_pos_energy")
        r_align = ratio("gate_up_align")
        r_balance = ratio("branch_balance")
        r_gu_ratio = ratio("gate_up_ratio")

        case1_ratio = None if (r_gate_peak is None or r_up_peak is None) else r_gate_peak * r_up_peak
        case2_ratio = None if (r_gate_ret is None or r_align is None) else r_gate_ret * math.sqrt(r_align)
        case3_ratio = r_balance
        struct_ratio = None if (r_gain is None or r_input is None) else r_gain / r_input

        dominant = "n/a"
        dominant_share = None
        if None not in (struct_ratio, case1_ratio, case2_ratio, case3_ratio):
            struct_log = math.log(struct_ratio)
            contribs = {
                "case1": math.log(case1_ratio),
                "case2": math.log(case2_ratio),
                "case3": math.log(case3_ratio),
            }
            if abs(struct_log) < 1e-4:
                dominant = "none"
            else:
                direction = 1.0 if struct_log > 0 else -1.0
                aligned = {name: direction * value for name, value in contribs.items()}
                pos_total = sum(max(0.0, value) for value in aligned.values())
                best_case, best_value = max(aligned.items(), key=lambda item: item[1])
                if pos_total <= 0 or best_value <= 0:
                    dominant = "residual"
                else:
                    dominant = best_case
                    dominant_share = 100.0 * best_value / pos_total

        rows.append(dict(
            layer=layer,
            input_pct=_pct_change(r_input),
            output_pct=_pct_change(r_output),
            gain_pct=_pct_change(r_gain),
            struct_pct=_pct_change(struct_ratio),
            case1_pct=_pct_change(case1_ratio),
            gate_peak_pct=_pct_change(r_gate_peak),
            up_peak_pct=_pct_change(r_up_peak),
            case2_pct=_pct_change(case2_ratio),
            gate_ret_pct=_pct_change(r_gate_ret),
            gate_pos_pct=_pct_change(r_gate_pos),
            align_sqrt_pct=None if r_align is None else _pct_change(math.sqrt(r_align)),
            case3_pct=_pct_change(case3_ratio),
            gu_ratio_pct=_pct_change(r_gu_ratio),
            dominant=dominant,
            dominant_share=dominant_share,
        ))
    logit_comparison = None
    cal_a = (baseline_report.get("logit_calibration") or {}).get(resolved_a)
    cal_b = (target_report.get("logit_calibration") or {}).get(resolved_b)
    if cal_a and cal_b:
        logit_comparison = {}
        for metric in (
            "pre_head_norm",
            "pre_head_norm_cv",
            "pre_head_peakiness",
            "pre_head_anisotropy",
            "pre_head_eff_rank",
            "pre_head_top1_var_frac",
            "lm_head_row_rms",
            "head_alignment_gain",
            "raw_logit_std",
            "logit_std",
            "entropy",
            "top1_prob",
            "nll_at_1",
            "optimal_temp",
            "optimal_nll",
            "delta_nll_optimal",
        ):
            if metric not in cal_a and metric not in cal_b:
                continue
            va = cal_a.get(metric)
            vb = cal_b.get(metric)
            logit_comparison[metric] = dict(
                baseline=va,
                target=vb,
                diff=None if (va is None or vb is None) else vb - va,
                pct=_pct_change(_safe_ratio(vb, va)),
            )
    return dict(mode_a=resolved_a, mode_b=resolved_b, layers=rows, logit_comparison=logit_comparison)


def print_swiglu_report_comparison(comparison):
    def fmt_pct(value):
        return "n/a" if value is None else f"{value:+.2f}%"

    print0(f"SwiGLU checkpoint comparison ({comparison['mode_a']} -> {comparison['mode_b']}):")
    print0(
        "  struct% = gain%/input% (structural gain change beyond input_norm scaling) ~= "
        "case1 (gate_peak * up_peak) * case2 (gate_ret * sqrt(align)) * case3 (balance)"
    )
    print0(
        "Layer | input% | gain% | struct% | case1% (g_pk/u_pk) | "
        "case2% (ret/sqrt_aln; pos) | case3% (bal; g/u) | dominant"
    )
    case_counts = {"case1": 0, "case2": 0, "case3": 0}
    for row in comparison["layers"]:
        if row["dominant"] in case_counts:
            case_counts[row["dominant"]] += 1
        dom = (
            f"{row['dominant']} ({row['dominant_share']:.0f}%)"
            if row["dominant_share"] is not None else row["dominant"]
        )
        print0(
            f"{row['layer']} | {fmt_pct(row['input_pct'])} | {fmt_pct(row['gain_pct'])} | "
            f"{fmt_pct(row['struct_pct'])} | "
            f"{fmt_pct(row['case1_pct'])} ({fmt_pct(row['gate_peak_pct'])}/{fmt_pct(row['up_peak_pct'])}) | "
            f"{fmt_pct(row['case2_pct'])} ({fmt_pct(row['gate_ret_pct'])}/{fmt_pct(row['align_sqrt_pct'])}; "
            f"{fmt_pct(row['gate_pos_pct'])}) | "
            f"{fmt_pct(row['case3_pct'])} ({fmt_pct(row['gu_ratio_pct'])}) | {dom}"
        )
    print0(
        "Dominant case counts across layers: "
        f"case1 (peakiness)={case_counts['case1']}, "
        f"case2 (gate/alignment)={case_counts['case2']}, "
        f"case3 (branch balance)={case_counts['case3']}"
    )
    logit_cmp = comparison.get("logit_comparison")
    if logit_cmp:
        print0(f"Logit calibration comparison ({comparison['mode_a']} -> {comparison['mode_b']}):")
        print0("Metric | baseline | target | diff | change (%)")
        for metric, vals in logit_cmp.items():
            diff = "n/a" if vals["diff"] is None else f"{vals['diff']:+.5f}"
            print0(
                f"{metric} | {format_number(vals['baseline'])} | {format_number(vals['target'])} | "
                f"{diff} | {fmt_pct(vals['pct'])}"
            )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["base", "sft", "rl"], default="base")
    parser.add_argument("--model-tag", default=None)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--eval-tokens", type=int, default=524288)
    parser.add_argument("--device-batch-size", type=int, default=4)
    parser.add_argument("--eval-capacity", type=float, default=None)
    parser.add_argument("--device-type", choices=["", "cuda", "cpu", "mps"], default="")
    parser.add_argument("--norm-location", choices=["mlp", "swiglu"], default="mlp", help="measure MLP boundaries (default) or concatenated gate/up inputs and gated-product output of SwiGLU")
    parser.add_argument("--per-expert", action="store_true", help="retain individual expert statistics in JSON; console always summarizes each layer")
    parser.add_argument("--check-logits", action="store_true", help="measure next-token predictive entropy, logit std, top-1 prob, and temperature-scaled NLL calibration")
    parser.add_argument("--logit-temperatures", type=str, default=None, help="comma-separated temperatures for --check-logits (default: 0.7,0.8,0.85,0.9,0.95,1.0,1.05,1.1,1.15,1.2,1.3)")
    parser.add_argument("--output", type=Path, default=None, help="write full statistics as JSON on rank 0")
    parser.add_argument("--compare-json", nargs=2, type=Path, metavar=("BASELINE_JSON", "TARGET_JSON"), default=None, help="compare two saved --norm-location swiglu JSON reports and attribute structural gain changes to case 1/2/3")
    parser.add_argument("--compare-modes", nargs=2, metavar=("MODE_A", "MODE_B"), default=None, help="modes to compare for --compare-json (default: baseline if present else enabled)")
    args = parser.parse_args()
    if args.compare_json is None and (args.eval_tokens <= 0 or args.device_batch_size <= 0):
        parser.error("--eval-tokens and --device-batch-size must be positive")
    if args.logit_temperatures is not None:
        try:
            parse_temperatures(args.logit_temperatures)
        except ValueError as exc:
            parser.error(str(exc))
    return args


@torch.no_grad()
def summarize_zerosum_kappa_loss(model):
    alpha_sum = 0.0
    bias_sum = 0.0
    alpha_abs_sum = 0.0
    bias_abs_sum = 0.0
    expert_count = 0
    for module in model.modules():
        if isinstance(module, Qwen3MLPExperts) and module.kappa_swiglu_enabled:
            alpha_mean, bias_mean = module.zerosum_kappa_expert_means()
            alpha_sum += alpha_mean.square().sum().item()
            bias_sum += bias_mean.square().sum().item()
            alpha_abs_sum += alpha_mean.abs().sum().item()
            bias_abs_sum += bias_mean.abs().sum().item()
            expert_count += alpha_mean.numel()

    total_loss = alpha_sum + bias_sum
    report = dict(
        expert_count=expert_count, alpha_loss=alpha_sum, bias_loss=bias_sum, total_loss=total_loss,
        mean_alpha_loss=alpha_sum / expert_count if expert_count else None,
        mean_bias_loss=bias_sum / expert_count if expert_count else None,
        mean_total_loss=total_loss / expert_count if expert_count else None,
        mean_abs_alpha_mean=alpha_abs_sum / expert_count if expert_count else None,
        mean_abs_bias_mean=bias_abs_sum / expert_count if expert_count else None,
    )
    return {name: value if value is not None and math.isfinite(value) else None for name, value in report.items()}


def main():
    args = parse_args()
    compare_json = getattr(args, "compare_json", None)
    if compare_json is not None:
        baseline_path, target_path = compare_json
        baseline_report = json.loads(baseline_path.read_text())
        target_report = json.loads(target_path.read_text())
        compare_modes = getattr(args, "compare_modes", None)
        mode_a, mode_b = compare_modes if compare_modes is not None else (None, None)
        comparison = compare_swiglu_reports(baseline_report, target_report, mode_a=mode_a, mode_b=mode_b)
        print_swiglu_report_comparison(comparison)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
            print0(f"Wrote {args.output}")
        return
    device_type = args.device_type or autodetect_device_type()
    _, rank, _, world_size, device = compute_init(device_type)
    probe = LatentNormProbe(per_expert=True, norm_location=args.norm_location)
    check_logits = bool(getattr(args, "check_logits", False))
    logit_temperatures = parse_temperatures(getattr(args, "logit_temperatures", None)) if check_logits else None
    logit_probe = LogitCalibrationProbe(temperatures=logit_temperatures) if check_logits else None
    states = []
    try:
        model, tokenizer, meta = load_model(
            args.source, device, phase="eval", model_tag=args.model_tag,
            step=args.step, eval_capacity=args.eval_capacity,
        )
        model.eval()
        zerosum_kappa_loss = summarize_zerosum_kappa_loss(model)
        states = [(module, module.kappa_swiglu_enabled) for module in model.modules()
                  if isinstance(module, (Qwen3MLP, Qwen3MLPExperts))]
        names = probe.install(model)
        if not names:
            raise RuntimeError("Checkpoint has no supported Qwen3 dense or expert MLP layers")
        if logit_probe is not None:
            logit_probe.install(model)
        has_kappa = any(enabled for _, enabled in states)
        modes = ("enabled", "disabled") if has_kappa else ("baseline",)
        sequence_len = meta["model_config"]["sequence_len"]
        tokens_per_step = args.device_batch_size * sequence_len * world_size
        steps = max(1, math.ceil(args.eval_tokens / tokens_per_step))
        print0(f"Checkpoint step: {meta['step']} | tokens per mode: {steps * tokens_per_step:,}")
        print0(
            f"Zero-sum kappa loss (unweighted): alpha={format_number(zerosum_kappa_loss['alpha_loss'])}, "
            f"bias={format_number(zerosum_kappa_loss['bias_loss'])}, "
            f"total={format_number(zerosum_kappa_loss['total_loss'])}"
        )
        print0(
            f"Mean zero-sum loss per expert (n={zerosum_kappa_loss['expert_count']}): "
            f"alpha={format_number(zerosum_kappa_loss['mean_alpha_loss'])}, "
            f"bias={format_number(zerosum_kappa_loss['mean_bias_loss'])}, "
            f"total={format_number(zerosum_kappa_loss['mean_total_loss'])}"
        )
        print0(
            "Mean absolute expert coefficient mean (before squaring): "
            f"alpha={format_number(zerosum_kappa_loss['mean_abs_alpha_mean'])}, "
            f"bias={format_number(zerosum_kappa_loss['mean_abs_bias_mean'])}"
        )
        if has_kappa:
            print0("Eager inference; each batch is evaluated enabled then disabled, without reloading data.")
        else:
            print0("No enabled kappa: one baseline pass, with no synthetic on/off comparison.")
        loader = iter(build_loader(tokenizer, args.device_batch_size, sequence_len, args.split, device))
        autocast = torch.amp.autocast(device_type="cuda", dtype=COMPUTE_DTYPE) if device_type == "cuda" else nullcontext()
        with torch.inference_mode(), autocast:
            for step in range(steps):
                inputs, targets = next(loader)
                for mode in modes:
                    probe.mode = mode
                    for module, originally_enabled in states:
                        module.set_kappa_swiglu_enabled(originally_enabled and mode == "enabled")
                    _, losses = model(inputs, targets)
                    probe.observe("model", f"{mode}/nll", losses["ntp_loss"])
                    if logit_probe is not None:
                        logit_probe.observe_batch(model, targets, probe, mode)
                if step == 0 or (step + 1) % 10 == 0 or step + 1 == steps:
                    print0(f"Processed {step + 1}/{steps} batches ({', '.join(modes)})")
        summaries = probe.summaries()
        expert_summaries = summarize_experts(names, summaries)
        logit_calibration = (
            summarize_logit_calibration(summaries, modes, logit_temperatures, logit_probe=logit_probe)
            if check_logits else None
        )
        print_comparisons(names, summaries, expert_summaries, args.norm_location)
        for mode in modes:
            print0(f"{mode} validation NLL: {format_number(summaries[f'model/{mode}/nll']['mean'])}")
        if logit_calibration:
            print_logit_calibration(logit_calibration)
        nonfinite = sum(stats["nonfinite"] for stats in summaries.values())
        if nonfinite:
            print0(f"WARNING: {nonfinite} nonfinite observations excluded; inspect JSON counts.")
        if args.output is not None and rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            output_summaries = summaries
            layer_kappa_enabled = probe.layer_kappa_enabled
            if not args.per_expert:
                output_summaries = {key: stats for key, stats in summaries.items() if key.split("/", 1)[0] in names or key.startswith("model/")}
                layer_kappa_enabled = {name: enabled for name, enabled in layer_kappa_enabled.items() if name in names}
            report = dict(
                source=args.source, model_tag=args.model_tag, step=meta["step"], split=args.split,
                tokens_per_mode=steps * tokens_per_step, world_size=world_size, modes=modes,
                layer_kappa_enabled=layer_kappa_enabled, statistics=output_summaries,
                expert_summary=expert_summaries,
                zerosum_kappa_loss=zerosum_kappa_loss,
                norm_location=args.norm_location,
                swiglu_norm_output=bool(getattr(model.config, "swiglu_norm_output", False)),
                norm_definition=(
                    {"input": "concat(gate_proj(x), up_proj(x))", "output": "activated gate * up_proj(x) (before any swiglu_norm_output RMSNorm)"}
                    if args.norm_location == "swiglu" else {"input": "MLP input", "output": "MLP output after down-projection"}
                ),
            )
            if logit_calibration is not None:
                report["logit_calibration"] = logit_calibration
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print0(f"Wrote {args.output}")
    finally:
        if logit_probe is not None:
            logit_probe.remove()
        probe.remove()
        for module, enabled in states:
            module.set_kappa_swiglu_enabled(enabled)
        compute_cleanup()


if __name__ == "__main__":
    main()