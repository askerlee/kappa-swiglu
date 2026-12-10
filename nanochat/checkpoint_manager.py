"""
Utilities for saving and loading model/optim/state checkpoints.
"""
import copy
import os
import re
import glob
import json
import hashlib
import logging
import torch

from nanochat.common import get_base_dir
from nanochat.gpt import GPT, get_moe_layer_indices
from nanochat.configuration_nanomoe_gpt import GPTConfig
from nanochat.tokenizer import get_tokenizer
from nanochat.common import setup_default_logging

# Set up logging
setup_default_logging()
logger = logging.getLogger(__name__)
def log0(message):
    if int(os.environ.get('RANK', 0)) == 0:
        logger.info(message)

def _patch_missing_config_keys(model_config_kwargs):
    """Add default values for new config keys missing in old checkpoints."""
    if "kappa_bias_start_layer" in model_config_kwargs:
        legacy_start_layer = model_config_kwargs.pop("kappa_bias_start_layer")
        model_config_kwargs.setdefault("kappa_start_layer", legacy_start_layer)
    if (
        not model_config_kwargs.get("use_kappa_swiglu", False)
        and model_config_kwargs.get("kappa_input") == "gate_proj"
    ):
        model_config_kwargs["kappa_input"] = "router_probs"
        log0("Patching legacy unused kappa_input='gate_proj' in model config to 'router_probs'")
    # Old models were trained with full context (no sliding window)
    if "window_pattern" not in model_config_kwargs:
        model_config_kwargs["window_pattern"] = "L"
        log0(f"Patching missing window_pattern in model config to 'L'")
    if "use_aux_free_load_balancing" not in model_config_kwargs:
        model_config_kwargs["use_aux_free_load_balancing"] = False
    if "aux_free_load_balancing_bias_update_speed" not in model_config_kwargs:
        model_config_kwargs["aux_free_load_balancing_bias_update_speed"] = 1e-3
    if "num_moe_layers" not in model_config_kwargs:
        model_config_kwargs["num_moe_layers"] = -1


def _infer_use_qwen3_dense_mlp(model_data, model_config_kwargs):
    """Infer whether dense layers use the new gated Qwen3 MLP or the legacy ReLU^2 MLP."""
    if "use_qwen3_dense_mlp" in model_config_kwargs:
        return

    temp_config = GPTConfig(**model_config_kwargs)
    moe_layer_indices = set(get_moe_layer_indices(temp_config))
    missing_dense_gate_proj = False
    for layer_idx in range(temp_config.n_layer):
        if layer_idx in moe_layer_indices:
            continue
        gate_proj_key = f"transformer.h.{layer_idx}.mlp.gate_proj.weight"
        if gate_proj_key not in model_data:
            missing_dense_gate_proj = True
            break

    model_config_kwargs["use_qwen3_dense_mlp"] = not missing_dense_gate_proj
    if missing_dense_gate_proj:
        log0("Patching missing use_qwen3_dense_mlp in model config to False")


def _infer_kappa_bias(model_data, model_config_kwargs):
    """Infer expert gate-projection bias config for checkpoints with sparse metadata."""
    if "use_kappa_center" not in model_config_kwargs:
        has_kappa_center = any(
            key == "global_kappa_center"
            or re.match(r"^transformer\.h\.\d+\.mlp\.experts\.kappa_center$", key) is not None
            for key in model_data
        )
        if has_kappa_center:
            model_config_kwargs["use_kappa_center"] = True
            log0("Patching missing use_kappa_center in model config to True")

    if "use_kappa_swiglu" in model_config_kwargs:
        return

    kappa_bias_layers = []
    kappa_bias_patterns = (
        re.compile(r"^transformer\.h\.(\d+)\.mlp\.experts\.kappa_bias$"),
        re.compile(r"^transformer\.h\.(\d+)\.mlp\.experts\.kappa_bias_expert$"),
        re.compile(r"^transformer\.h\.(\d+)\.mlp\.experts\.kappa_bias_intermediate$"),
        re.compile(r"^transformer\.h\.(\d+)\.mlp\.experts\.kappa_bias_residual$"),
    )
    for key in model_data:
        for pattern in kappa_bias_patterns:
            match = pattern.match(key)
            if match is not None:
                kappa_bias_layers.append(int(match.group(1)))
                break

    use_kappa_swiglu = bool(kappa_bias_layers)
    model_config_kwargs["use_kappa_swiglu"] = use_kappa_swiglu
    if not use_kappa_swiglu:
        return

    inferred_start_layer = min(kappa_bias_layers)
    model_config_kwargs.setdefault("kappa_start_layer", inferred_start_layer)
    log0(
        "Patching missing expert kappa_bias config in model config to "
        f"enabled from layer {model_config_kwargs['kappa_start_layer']}"
    )


def _override_kappa_bias_values(model_data, model_kwargs):
    """Apply caller overrides to checkpoint expert kappa_bias tensors before loading."""
    disable_kappa_swiglu_sentinel = "__disable_kappa_swiglu_checkpoint_override__"
    kappa_bias_pattern = re.compile(r"^transformer\.h\.\d+\.mlp\.experts\.kappa_bias$")
    kappa_bias_expert_pattern = re.compile(r"^transformer\.h\.\d+\.mlp\.experts\.kappa_bias_expert$")
    kappa_bias_intermediate_pattern = re.compile(r"^transformer\.h\.\d+\.mlp\.experts\.kappa_bias_intermediate$")
    kappa_bias_residual_pattern = re.compile(r"^transformer\.h\.\d+\.mlp\.experts\.kappa_bias_residual$")
    kappa_bias_keys = [key for key in model_data if kappa_bias_pattern.match(key)]
    kappa_bias_expert_keys = [key for key in model_data if kappa_bias_expert_pattern.match(key)]
    kappa_bias_intermediate_keys = [key for key in model_data if kappa_bias_intermediate_pattern.match(key)]
    kappa_bias_residual_keys = [key for key in model_data if kappa_bias_residual_pattern.match(key)]
    if not kappa_bias_keys and not kappa_bias_expert_keys and not kappa_bias_intermediate_keys and not kappa_bias_residual_keys:
        return model_kwargs

    model_kwargs = dict(model_kwargs)
    kappa_bias_fill_value = model_kwargs.pop("kappa_bias_fill_value", None)
    if kappa_bias_fill_value is not None:
        model_kwargs.pop("use_kappa_swiglu", None)
        kappa_bias_fill_value = float(kappa_bias_fill_value)
        for key in kappa_bias_keys:
            model_data[key] = torch.full_like(model_data[key], kappa_bias_fill_value)
        for key in kappa_bias_expert_keys:
            model_data[key] = torch.ones_like(model_data[key])
        for key in kappa_bias_intermediate_keys:
            model_data[key] = torch.full_like(model_data[key], kappa_bias_fill_value)
        for key in kappa_bias_residual_keys:
            model_data[key] = torch.zeros_like(model_data[key])
        log0(
            "Preserving checkpoint expert kappa_bias parameters for loading and filling them "
            f"with {kappa_bias_fill_value:g}"
        )
        return model_kwargs

    if model_kwargs.get("use_kappa_swiglu") is not False:
        return model_kwargs

    model_kwargs.pop("use_kappa_swiglu", None)
    model_kwargs[disable_kappa_swiglu_sentinel] = True
    for key in kappa_bias_keys:
        model_data[key] = torch.zeros_like(model_data[key])
    for key in kappa_bias_expert_keys:
        model_data[key] = torch.ones_like(model_data[key])
    for key in kappa_bias_intermediate_keys:
        model_data[key] = torch.zeros_like(model_data[key])
    for key in kappa_bias_residual_keys:
        model_data[key] = torch.zeros_like(model_data[key])
    log0(
        "Preserving checkpoint expert kappa_bias parameters for loading and zeroing them "
        "because use_kappa_swiglu was overridden to False"
    )
    return model_kwargs

# disable_kappa_swiglu_sentinel is set in _override_kappa_bias_values().
# The call order is: _override_kappa_bias_values() -> _override_kappa_scale_values(), 
# so if use_kappa_swiglu is overriden to False, disable_kappa_swiglu_sentinel is already
# present in model_kwargs.
def _override_kappa_scale_values(model_data, model_kwargs):
    """Apply caller overrides to checkpoint kappa_scale tensors before loading."""
    disable_kappa_swiglu_sentinel = "__disable_kappa_swiglu_checkpoint_override__"
    kappa_scale_pattern = re.compile(r"^transformer\.h\.\d+\.mlp(?:\.experts)?\.kappa_scale$")
    global_kappa_scale_pattern = re.compile(r"^global_kappa_scale$")
    kappa_scale_keys = [key for key in model_data if kappa_scale_pattern.match(key)]
    global_kappa_scale_keys = [key for key in model_data if global_kappa_scale_pattern.match(key)]
    if not kappa_scale_keys and not global_kappa_scale_keys:
        return model_kwargs

    model_kwargs = dict(model_kwargs)
    disable_kappa_swiglu = bool(model_kwargs.pop(disable_kappa_swiglu_sentinel, False))
    kappa_scale_fill_value = model_kwargs.pop("kappa_scale_fill_value", None)
    if kappa_scale_fill_value is None:
        if not disable_kappa_swiglu:
            return model_kwargs
        kappa_scale_fill_value = 0.0

    kappa_scale_fill_value = float(kappa_scale_fill_value)
    for key in kappa_scale_keys:
        model_data[key] = torch.full_like(model_data[key], kappa_scale_fill_value)
    for key in global_kappa_scale_keys:
        model_data[key] = torch.full_like(model_data[key], kappa_scale_fill_value)
    if disable_kappa_swiglu and kappa_scale_fill_value == 0.0:
        log0(
            "Preserving checkpoint kappa_scale parameters for loading and zeroing them "
            "because use_kappa_swiglu was overridden to False"
        )
    else:
        log0(
            "Preserving checkpoint kappa_scale parameters for loading and filling them "
            f"with {kappa_scale_fill_value:g}"
        )
    return model_kwargs


def _resolve_kappa_end_layer(model_config):
    end_layer = getattr(model_config, "kappa_end_layer", None)
    if end_layer is None:
        return None
    end_layer = int(end_layer)
    if end_layer < 0:
        return max(0, int(getattr(model_config, "n_layer", 0)) + end_layer)
    return end_layer


def _kappa_bias_enabled_for_layer(model_config, layer_idx):
    if not bool(getattr(model_config, "use_kappa_swiglu", False)):
        return False
    if layer_idx < int(getattr(model_config, "kappa_start_layer", 0)):
        return False
    end_layer = _resolve_kappa_end_layer(model_config)
    return end_layer is None or layer_idx < end_layer


def _resize_ut_layer_scalars(value, target_shape, name):
    if value.ndim == 1:
        if value.shape[0] != target_shape[1]:
            raise ValueError(
                f"Legacy {name} shape {tuple(value.shape)} does not match n_layer={target_shape[1]}"
            )
        value = value.unsqueeze(0)
    if value.ndim != 2 or value.shape[1] != target_shape[1]:
        raise ValueError(
            f"{name} shape {tuple(value.shape)} is incompatible with target shape {target_shape}"
        )
    if value.shape[0] >= target_shape[0]:
        return value[:target_shape[0]].clone()
    extra_rows = value[-1:].expand(target_shape[0] - value.shape[0], -1)
    return torch.cat((value, extra_rows), dim=0).clone()


def _resize_ut_source_lambdas(value, total_ut_steps, n_layer, ut_destination):
    if value.ndim == 2:
        if value.shape[1] != n_layer:
            raise ValueError(
                f"Legacy ut_source_lambdas shape {tuple(value.shape)} does not match n_layer={n_layer}"
            )
        value = value[:, ut_destination]
    if value.ndim != 1:
        raise ValueError(
            f"ut_source_lambdas shape {tuple(value.shape)} is incompatible with "
            f"target shape {(total_ut_steps,)}"
        )
    if value.shape[0] >= total_ut_steps:
        return value[:total_ut_steps].clone()
    extra_values = value[-1:].expand(total_ut_steps - value.shape[0])
    return torch.cat((value, extra_values), dim=0).clone()


def _resize_ut_kappa_parameter(value, base_shape, total_ut_steps, name):
    if tuple(value.shape) == tuple(base_shape):
        value = value.unsqueeze(0)
    if value.ndim != len(base_shape) + 1 or tuple(value.shape[1:]) != tuple(base_shape):
        raise ValueError(
            f"{name} shape {tuple(value.shape)} is incompatible with target shape "
            f"{(total_ut_steps, *base_shape)}"
        )
    if value.shape[0] >= total_ut_steps:
        return value[:total_ut_steps].clone()
    extra_rows = value[-1:].expand(total_ut_steps - value.shape[0], *base_shape)
    return torch.cat((value, extra_rows), dim=0).clone()


def _resize_ut_kappa_parameters(model_data, model_config, total_ut_steps):
    total_ut_steps = 2 if getattr(model_config, "separate_base_sft_kappa", False) else 1
    granularity = getattr(model_config, "global_kappa_param_granularity", "per-gate")
    intermediate_size = 4 * model_config.n_embd
    moe_layer_indices = set(get_moe_layer_indices(model_config))
    for key in list(model_data):
        if key in {"global_kappa_bias", "global_kappa_scale", "global_kappa_center"}:
            base_shape = (1,)
        else:
            match = re.match(
                r"^transformer\.h\.(\d+)\.mlp(\.experts)?\.(kappa_(?:bias|scale|center))$",
                key,
            )
            if match is None:
                continue
            layer_idx = int(match.group(1))
            is_moe = match.group(2) is not None or layer_idx in moe_layer_indices
            param_name = match.group(3)
            if param_name == "kappa_center":
                base_shape = (
                    (model_config.n_exp,)
                    if granularity in {"per-gate", "per-expert"} and is_moe
                    else (1,)
                )
            elif granularity == "per-gate":
                base_shape = (
                    (model_config.n_exp, intermediate_size)
                    if is_moe
                    else (intermediate_size,)
                )
            elif granularity == "per-expert" and is_moe:
                base_shape = (model_config.n_exp,)
            else:
                base_shape = (1,)
        model_data[key] = _resize_ut_kappa_parameter(
            model_data[key], base_shape, total_ut_steps, key
        )


def _patch_missing_keys(model_data, model_config):
    """Add default values for new parameters that may be missing in old checkpoints."""
    checkpoint_device = next(
        (value.device for value in model_data.values() if torch.is_tensor(value)),
        torch.device("cpu"),
    )
    n_layer = model_config.n_layer
    total_ut_steps = int(getattr(model_config, "total_ut_steps", 1) or 1)
    num_kappa_slots = 2 if getattr(model_config, "separate_base_sft_kappa", False) else 1
    granularity = getattr(model_config, "global_kappa_param_granularity", "per-gate")
    intermediate_size = 4 * model_config.n_embd
    moe_layer_indices = set(get_moe_layer_indices(model_config))
    uses_qwen3_moe = bool(getattr(model_config, "use_qwen3_moe_mlp", True))
    uses_dense_kappa = bool(getattr(model_config, "use_qwen3_dense_mlp", True)) and bool(
        getattr(model_config, "constant_kappa_bias_dense_layers", False)
    )
    scalar_shape = (total_ut_steps, n_layer)
    # resid_lambdas defaults to 1.0 (identity scaling)
    if "resid_lambdas" not in model_data:
        model_data["resid_lambdas"] = torch.ones(scalar_shape, device=checkpoint_device)
        log0(f"Patching missing resid_lambdas in model data to 1.0")
    else:
        model_data["resid_lambdas"] = _resize_ut_layer_scalars(
            model_data["resid_lambdas"], scalar_shape, "resid_lambdas"
        )
    # x0_lambdas defaults to 0.0 (disabled)
    if "x0_lambdas" not in model_data:
        model_data["x0_lambdas"] = torch.zeros(scalar_shape, device=checkpoint_device)
        log0(f"Patching missing x0_lambdas in model data to 0.0")
    else:
        model_data["x0_lambdas"] = _resize_ut_layer_scalars(
            model_data["x0_lambdas"], scalar_shape, "x0_lambdas"
        )
    ut_destination = int(getattr(model_config, "ut_destination", 0)) % n_layer
    if "ut_source_lambdas" not in model_data:
        ut_source_lambdas = torch.ones(total_ut_steps, device=checkpoint_device)
        ut_source_lambdas[0] = 0.0
        model_data["ut_source_lambdas"] = ut_source_lambdas
        log0("Patching missing ut_source_lambdas in model data")
    else:
        model_data["ut_source_lambdas"] = _resize_ut_source_lambdas(
            model_data["ut_source_lambdas"],
            total_ut_steps,
            n_layer,
            ut_destination,
        )
    if model_config.n_exp > 1:
        for layer_idx in moe_layer_indices:
            gate_proj_key = f"transformer.h.{layer_idx}.mlp.experts.gate_proj"
            gate_proj_a_key = f"transformer.h.{layer_idx}.mlp.experts.gate_proj_a"
            gate_proj_b_key = f"transformer.h.{layer_idx}.mlp.experts.gate_proj_b"
            kappa_bias_key = f"transformer.h.{layer_idx}.mlp.experts.kappa_bias"
            kappa_bias_expert_key = f"transformer.h.{layer_idx}.mlp.experts.kappa_bias_expert"
            kappa_bias_intermediate_key = f"transformer.h.{layer_idx}.mlp.experts.kappa_bias_intermediate"
            kappa_bias_residual_key = f"transformer.h.{layer_idx}.mlp.experts.kappa_bias_residual"
            gate_proj = model_data.get(gate_proj_key)
            if gate_proj is not None and gate_proj.ndim != 3:
                raise ValueError(
                    f"Expected {gate_proj_key} to be a 3D dense tensor, got shape {tuple(gate_proj.shape)}"
                )
            model_data.pop(gate_proj_a_key, None)
            model_data.pop(gate_proj_b_key, None)
            if _kappa_bias_enabled_for_layer(model_config, layer_idx):
                if kappa_bias_key not in model_data:
                    expert_bias = model_data.pop(kappa_bias_expert_key, None)
                    intermediate_bias = model_data.pop(kappa_bias_intermediate_key, None)
                    residual_bias = model_data.pop(kappa_bias_residual_key, None)
                    if expert_bias is not None and intermediate_bias is not None:
                        kappa_bias = expert_bias.unsqueeze(1) * intermediate_bias.unsqueeze(0)
                        if residual_bias is not None:
                            kappa_bias = kappa_bias + residual_bias
                        model_data[kappa_bias_key] = kappa_bias
                    elif uses_qwen3_moe and granularity != "global":
                        if granularity == "per-gate":
                            kappa_bias_shape = (model_config.n_exp, intermediate_size)
                        elif granularity == "per-expert":
                            kappa_bias_shape = (model_config.n_exp,)
                        else:
                            kappa_bias_shape = (1,)
                        model_data[kappa_bias_key] = torch.zeros(
                            num_kappa_slots, *kappa_bias_shape, device=checkpoint_device
                        )
                else:
                    model_data.pop(kappa_bias_expert_key, None)
                    model_data.pop(kappa_bias_intermediate_key, None)
                    model_data.pop(kappa_bias_residual_key, None)
                if (
                    uses_qwen3_moe
                    and
                    granularity != "global"
                    and getattr(model_config, "kappa_input", "router_probs") in {"top_logits", "router_probs"}
                ):
                    kappa_scale_key = f"transformer.h.{layer_idx}.mlp.experts.kappa_scale"
                    if kappa_scale_key not in model_data:
                        if granularity == "per-gate":
                            kappa_scale_shape = (model_config.n_exp, intermediate_size)
                        elif granularity == "per-expert":
                            kappa_scale_shape = (model_config.n_exp,)
                        else:
                            kappa_scale_shape = (1,)
                        model_data[kappa_scale_key] = torch.zeros(
                            num_kappa_slots, *kappa_scale_shape, device=checkpoint_device
                        )
            expert_bias_key = f"transformer.h.{layer_idx}.mlp.router.expert_bias"
            if expert_bias_key not in model_data:
                model_data[expert_bias_key] = torch.zeros(
                    model_config.n_exp, dtype=torch.float32, device=checkpoint_device
                )
                log0(f"Patching missing {expert_bias_key} in model data to zeros")
    if uses_dense_kappa:
        for layer_idx in range(n_layer):
            if layer_idx in moe_layer_indices or not _kappa_bias_enabled_for_layer(model_config, layer_idx):
                continue
            kappa_bias_key = f"transformer.h.{layer_idx}.mlp.kappa_bias"
            if granularity != "global" and kappa_bias_key not in model_data:
                kappa_bias_shape = (intermediate_size,) if granularity == "per-gate" else (1,)
                model_data[kappa_bias_key] = torch.zeros(
                    num_kappa_slots, *kappa_bias_shape, device=checkpoint_device
                )
    has_active_moe_kappa = uses_qwen3_moe and any(
        _kappa_bias_enabled_for_layer(model_config, layer_idx) for layer_idx in moe_layer_indices
    )
    has_active_dense_kappa = uses_dense_kappa and any(
        _kappa_bias_enabled_for_layer(model_config, layer_idx)
        for layer_idx in range(n_layer)
        if layer_idx not in moe_layer_indices
    )
    if granularity == "global" and (has_active_moe_kappa or has_active_dense_kappa):
        model_data.setdefault(
            "global_kappa_bias",
            torch.zeros(num_kappa_slots, 1, device=checkpoint_device),
        )
        if has_active_moe_kappa and getattr(model_config, "kappa_input", "router_probs") in {"top_logits", "router_probs"}:
            model_data.setdefault(
                "global_kappa_scale",
                torch.zeros(num_kappa_slots, 1, device=checkpoint_device),
            )
    _resize_ut_kappa_parameters(model_data, model_config, total_ut_steps)


def _optimizer_shard_path(checkpoint_dir, step, rank):
    return os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")


def _parse_checkpoint_filename(filename):
    match = re.match(r"model_(\d+)\.pt$", filename)
    if match is not None:
        return int(match.group(1)), "model"

    match = re.match(r"meta_(\d+)\.json$", filename)
    if match is not None:
        return int(match.group(1)), "meta"

    match = re.match(r"optim_(\d+)_rank(\d+)\.pt$", filename)
    if match is not None:
        return int(match.group(1)), f"optim_rank{int(match.group(2))}"

    return None, None


def _checkpoint_step_from_filename(filename):
    step, _ = _parse_checkpoint_filename(filename)
    return step


def _checkpoint_files_for_step(checkpoint_dir, step):
    checkpoint_files = {}
    if not os.path.isdir(checkpoint_dir):
        return checkpoint_files

    for entry in os.scandir(checkpoint_dir):
        if not entry.is_file():
            continue
        entry_step, role = _parse_checkpoint_filename(entry.name)
        if entry_step != step or role is None:
            continue
        checkpoint_files[role] = entry.path

    return checkpoint_files


def _older_checkpoint_steps(checkpoint_dir, step):
    if not os.path.isdir(checkpoint_dir):
        return []

    older_steps = set()
    for entry in os.scandir(checkpoint_dir):
        if not entry.is_file():
            continue
        entry_step = _checkpoint_step_from_filename(entry.name)
        if entry_step is not None and entry_step < step:
            older_steps.add(entry_step)

    return sorted(older_steps, reverse=True)


def _checkpoint_file_size_tolerance(role, reference_size):
    if role == "model":
        return 0
    return max(16, min(4096, reference_size // 100))


def _expected_checkpoint_roles(expected_optimizer_ranks=None):
    expected_roles = {"model"}
    if expected_optimizer_ranks is not None:
        expected_roles.update(f"optim_rank{rank}" for rank in expected_optimizer_ranks)
    return expected_roles


def _checkpoint_model_signature(model_data):
    layout = [
        (name, list(tensor.shape), str(tensor.dtype), list(tensor.stride()))
        for name, tensor in sorted(model_data.items())
    ]
    payload = json.dumps([str(torch.__version__), layout]).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _saved_checkpoint_model_signature(checkpoint_dir, step):
    meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
    try:
        with open(meta_path, encoding="utf-8") as meta_file:
            metadata = json.load(meta_file)
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return metadata.get("checkpoint_model_signature")


def _find_comparison_checkpoint_files(checkpoint_dir, step, expected_roles, model_signature=None):
    for older_step in _older_checkpoint_steps(checkpoint_dir, step):
        candidate_files = _checkpoint_files_for_step(checkpoint_dir, older_step)
        if expected_roles.issubset(candidate_files):
            if model_signature is not None and _saved_checkpoint_model_signature(checkpoint_dir, older_step) != model_signature:
                continue
            return older_step, candidate_files
    return None, None


def find_optimizer_shard_ranks(checkpoint_dir, step):
    shard_pattern = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank*.pt")
    ranks = []
    for shard_path in glob.glob(shard_pattern):
        match = re.search(r"_rank(\d+)\.pt$", os.path.basename(shard_path))
        if match is not None:
            ranks.append(int(match.group(1)))
    return sorted(ranks)


def inspect_optimizer_shards(checkpoint_dir, step, saved_world_size=None):
    available_ranks = find_optimizer_shard_ranks(checkpoint_dir, step)
    detected_world_size = len(available_ranks)
    if saved_world_size is None:
        saved_world_size = detected_world_size

    expected_ranks = list(range(saved_world_size)) if saved_world_size > 0 else []
    missing_ranks = [saved_rank for saved_rank in expected_ranks if saved_rank not in available_ranks]

    return {
        "available_ranks": available_ranks,
        "detected_world_size": detected_world_size,
        "saved_world_size": saved_world_size,
        "expected_ranks": expected_ranks,
        "missing_ranks": missing_ranks,
    }


def _clone_optimizer_state_value(value):
    if torch.is_tensor(value):
        return value.clone()
    return copy.deepcopy(value)


def _require_complete_shard_entries(shard_entries, description):
    present_entries = [entry for entry in shard_entries if entry is not None]
    if not present_entries:
        return None
    if len(present_entries) != len(shard_entries):
        missing_ranks = [idx for idx, entry in enumerate(shard_entries) if entry is None]
        raise ValueError(f"Incomplete optimizer state for {description}; missing shards {missing_ranks}")
    return present_entries


def _resize_optimizer_ut_kappa_state(value, param, param_name):
    if not (param_name and "kappa_" in param_name) or not torch.is_tensor(value):
        return value
    if value.ndim == param.ndim - 1 and value.shape == param.shape[1:]:
        value = value.unsqueeze(0)
    if value.ndim != param.ndim or value.shape[1:] != param.shape[1:]:
        return value
    if value.shape[0] >= param.shape[0]:
        return value[:param.shape[0]].clone()
    extra_rows = value[-1:].expand(param.shape[0] - value.shape[0], *param.shape[1:])
    return torch.cat((value, extra_rows), dim=0).clone()


def _reshard_adamw_state(
    shard_entries,
    param,
    rank,
    current_world_size,
    param_name=None,
    ut_destination=None,
    replicated=False,
):
    if param.numel() < 1024 or replicated:
        local_state = {}
        for key, value in shard_entries[0].items():
            resized_value = _resize_optimizer_ut_kappa_state(value, param, param_name)
            if (
                param_name == "ut_source_lambdas"
                and torch.is_tensor(value)
                and value.ndim == 2
                and param.ndim == 1
                and value.shape[0] == param.shape[0]
            ):
                if ut_destination is None or not (0 <= ut_destination < value.shape[1]):
                    raise ValueError(
                        "Legacy ut_source_lambdas optimizer state requires a valid ut_destination"
                    )
                local_state[key] = value[:, ut_destination].clone()
            elif (
                torch.is_tensor(value)
                and value.ndim > 0
                and value.shape != param.shape
                and value.shape == param.shape[1:]
            ):
                local_state[key] = value.unsqueeze(0).expand_as(param).clone()
            elif resized_value is not value:
                local_state[key] = resized_value
            else:
                local_state[key] = _clone_optimizer_state_value(value)
        return local_state

    if param.shape[0] % current_world_size != 0:
        raise ValueError(
            "AdamW optimizer state reshard requires shape[0] divisible by current world size. "
            f"Got shape[0]={param.shape[0]} and world size={current_world_size}."
        )

    rank_size = param.shape[0] // current_world_size
    start = rank * rank_size
    end = start + rank_size
    local_state = {}
    for key, value in shard_entries[0].items():
        if torch.is_tensor(value) and value.ndim > 0:
            full_value = torch.cat([entry[key] for entry in shard_entries], dim=0)
            full_value = _resize_optimizer_ut_kappa_state(full_value, param, param_name)
            if full_value.shape[0] != param.shape[0]:
                raise ValueError(
                    f"AdamW state shape mismatch for key '{key}': "
                    f"reconstructed dim0={full_value.shape[0]}, expected={param.shape[0]}"
                )
            local_state[key] = full_value[start:end].clone()
        else:
            local_state[key] = _clone_optimizer_state_value(value)
    return local_state


def _reshard_muon_state(shard_entries, num_params, rank, current_world_size):
    chunk_size = (num_params + current_world_size - 1) // current_world_size
    start = rank * chunk_size
    end = min(start + chunk_size, num_params)
    local_state = {}

    for key, value in shard_entries[0].items():
        if torch.is_tensor(value) and value.ndim > 0:
            full_value = torch.cat([entry[key] for entry in shard_entries], dim=0)
            if full_value.shape[0] < num_params:
                raise ValueError(
                    f"Muon state shape mismatch for key '{key}': "
                    f"reconstructed dim0={full_value.shape[0]}, expected at least {num_params}"
                )
            full_value = full_value[:num_params]
            local_value = value.new_zeros((chunk_size, *value.shape[1:]))
            if start < num_params:
                local_value[:end - start].copy_(full_value[start:end])
            local_state[key] = local_value
        else:
            local_state[key] = _clone_optimizer_state_value(value)
    return local_state


def _reshard_stacked_matrix_state(shard_entries, num_params, rank, current_world_size, optimizer_name):
    chunk_size = (num_params + current_world_size - 1) // current_world_size
    start = rank * chunk_size
    end = min(start + chunk_size, num_params)
    local_state = {}

    for key, value in shard_entries[0].items():
        if torch.is_tensor(value) and value.ndim > 0:
            full_value = torch.cat([entry[key] for entry in shard_entries], dim=0)
            if full_value.shape[0] < num_params:
                raise ValueError(
                    f"{optimizer_name} state shape mismatch for key '{key}': "
                    f"reconstructed dim0={full_value.shape[0]}, expected at least {num_params}"
                )
            full_value = full_value[:num_params]
            local_value = value.new_zeros((chunk_size, *value.shape[1:]))
            if start < num_params:
                local_value[:end - start].copy_(full_value[start:end])
            local_state[key] = local_value
        else:
            local_state[key] = _clone_optimizer_state_value(value)
    return local_state


def reshard_optimizer_state_dict(shard_state_dicts, optimizer, rank=0, saved_world_size=1, current_world_size=1):
    if not shard_state_dicts:
        raise ValueError("No optimizer state shards provided for resharding")
    if current_world_size <= 0:
        raise ValueError(f"Current optimizer world size must be positive, got {current_world_size}")
    if not (0 <= rank < current_world_size):
        raise ValueError(f"Optimizer rank {rank} is out of bounds for world size {current_world_size}")

    saved_param_groups = shard_state_dicts[0]["param_groups"]
    current_param_groups = optimizer.param_groups
    if len(saved_param_groups) != len(current_param_groups):
        raise ValueError(
            "Optimizer param group count mismatch between checkpoint and current optimizer: "
            f"{len(saved_param_groups)} != {len(current_param_groups)}"
        )

    resharded_state = {}
    for group_idx, (saved_group, current_group) in enumerate(zip(saved_param_groups, current_param_groups)):
        saved_param_ids = saved_group.get("params", [])
        current_params = current_group.get("params", [])
        if len(saved_param_ids) != len(current_params):
            raise ValueError(
                f"Optimizer param count mismatch in group {group_idx}: "
                f"{len(saved_param_ids)} != {len(current_params)}"
            )

        saved_kind = saved_group.get("kind")
        current_kind = current_group.get("kind")
        if saved_kind != current_kind:
            raise ValueError(
                f"Optimizer group kind mismatch in group {group_idx}: "
                f"checkpoint={saved_kind}, current={current_kind}"
            )

        if saved_kind == "adamw":
            param_names = current_group.get("debug_param_names", [])
            ut_destination = current_group.get("ut_destination")
            for param_idx, (param_id, param) in enumerate(zip(saved_param_ids, current_params)):
                shard_entries = _require_complete_shard_entries(
                    [shard_state_dict["state"].get(param_id) for shard_state_dict in shard_state_dicts],
                    f"AdamW parameter {param_id}",
                )
                if shard_entries is None:
                    continue
                param_name = param_names[param_idx] if param_idx < len(param_names) else None
                resharded_state[param_id] = _reshard_adamw_state(
                    shard_entries,
                    param,
                    rank,
                    current_world_size,
                    param_name=param_name,
                    ut_destination=ut_destination,
                    replicated='active_kappa_slot' in current_group,
                )
        elif saved_kind in ("muon", "muonh"):
            if not saved_param_ids:
                continue
            state_param_id = saved_param_ids[0]
            shard_entries = _require_complete_shard_entries(
                [shard_state_dict["state"].get(state_param_id) for shard_state_dict in shard_state_dicts],
                f"{saved_kind.capitalize()} group {group_idx}",
            )
            if shard_entries is None:
                continue
            resharded_state[state_param_id] = _reshard_muon_state(
                shard_entries,
                len(current_params),
                rank,
                current_world_size,
            )
        elif saved_kind == "aurora":
            if not saved_param_ids:
                continue
            state_param_id = saved_param_ids[0]
            shard_entries = _require_complete_shard_entries(
                [shard_state_dict["state"].get(state_param_id) for shard_state_dict in shard_state_dicts],
                f"Aurora group {group_idx}",
            )
            if shard_entries is None:
                continue
            resharded_state[state_param_id] = _reshard_stacked_matrix_state(
                shard_entries,
                len(current_params),
                rank,
                current_world_size,
                "Aurora",
            )
        else:
            raise ValueError(f"Unsupported optimizer kind '{saved_kind}' in checkpoint group {group_idx}")

    return {
        "state": resharded_state,
        "param_groups": copy.deepcopy(saved_param_groups),
    }


def _migrate_optimizer_param_group_names(state_dict):
    for group in state_dict.get("param_groups", []):
        if group.get("name") == "kappa_bias":
            group["name"] = "kappa_params"
    return state_dict


def load_optimizer_state_dict(checkpoint_dir, step, optimizer, device, rank=0, current_world_size=1, saved_world_size=None):
    shard_info = inspect_optimizer_shards(checkpoint_dir, step, saved_world_size=saved_world_size)
    available_ranks = shard_info["available_ranks"]
    saved_world_size = shard_info["saved_world_size"]
    if saved_world_size <= 0:
        raise FileNotFoundError(f"No optimizer checkpoint shards found for step {step} in {checkpoint_dir}")

    expected_ranks = shard_info["expected_ranks"]
    missing_ranks = shard_info["missing_ranks"]
    if missing_ranks:
        raise FileNotFoundError(
            f"Missing optimizer checkpoint shards for step {step}: expected ranks {expected_ranks}, "
            f"found {available_ranks}"
        )

    if current_world_size == saved_world_size:
        state_dict = torch.load(_optimizer_shard_path(checkpoint_dir, step, rank), map_location=device)
        return _migrate_optimizer_param_group_names(state_dict)

    shard_state_dicts = [
        torch.load(_optimizer_shard_path(checkpoint_dir, step, saved_rank), map_location=device)
        for saved_rank in expected_ranks
    ]
    state_dict = reshard_optimizer_state_dict(
        shard_state_dicts,
        optimizer,
        rank=rank,
        saved_world_size=saved_world_size,
        current_world_size=current_world_size,
    )
    return _migrate_optimizer_param_group_names(state_dict)

# the sharding being handled is optimizer-state sharding, not model-weight sharding. 
# Rank 0 saves one full model checkpoint, while every rank saves its own optimizer 
# shard as optim_<step>_rank<rank>.pt. 
# It's data-parallel training with a custom ZeRO-2-style optimizer/update sharding scheme, 
# not FSDP or tensor/pipeline/expert parallelism.
def save_checkpoint(checkpoint_dir, step, model_data, optimizer_data, meta_data, rank=0):
    if rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        # Save the model state parameters
        model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
        torch.save(model_data, model_path)
        logger.info(f"Saved model parameters to: {model_path}")
        # Save the metadata dict as json
        meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({
                **meta_data,
                "checkpoint_model_signature": _checkpoint_model_signature(model_data),
            }, f, indent=2)
        logger.info(f"Saved metadata to: {meta_path}")
    # Note that optimizer state is sharded across ranks, so each rank must save its own.
    if optimizer_data is not None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        optimizer_path = _optimizer_shard_path(checkpoint_dir, step, rank)
        torch.save(optimizer_data, optimizer_path)
        logger.info(f"Saved optimizer state to: {optimizer_path}")


def snapshot_checkpoint_file_sizes(checkpoint_dir, step, expected_optimizer_ranks=None, model_data=None):
    expected_roles = _expected_checkpoint_roles(expected_optimizer_ranks)
    model_signature = (
        _checkpoint_model_signature(model_data)
        if model_data is not None
        else _saved_checkpoint_model_signature(checkpoint_dir, step)
    )
    comparison_step, comparison_files = _find_comparison_checkpoint_files(
        checkpoint_dir,
        step,
        expected_roles,
        model_signature=model_signature,
    )

    if comparison_files is None:
        logger.warning(
            "Skipping checkpoint file size validation for step %06d; no previous checkpoint with matching file layout and model signature was found.",
            step,
        )
        return None, None

    return comparison_step, {
        role: os.path.getsize(comparison_files[role])
        for role in sorted(expected_roles)
    }


def validate_checkpoint_file_sizes(
    checkpoint_dir,
    step,
    expected_optimizer_ranks=None,
    comparison_step=None,
    reference_file_sizes=None,
):
    expected_roles = _expected_checkpoint_roles(expected_optimizer_ranks)

    current_files = _checkpoint_files_for_step(checkpoint_dir, step)
    missing_roles = sorted(expected_roles.difference(current_files))
    if missing_roles:
        raise ValueError(
            f"Checkpoint step {step:06d} is missing expected files for size validation: "
            f"{', '.join(missing_roles)}"
        )

    if reference_file_sizes is None:
        comparison_step, reference_file_sizes = snapshot_checkpoint_file_sizes(
            checkpoint_dir,
            step,
            expected_optimizer_ranks=expected_optimizer_ranks,
        )
        if reference_file_sizes is None:
            return None

    missing_reference_roles = sorted(expected_roles.difference(reference_file_sizes))
    if missing_reference_roles:
        raise ValueError(
            "Checkpoint file size reference is missing expected roles: "
            f"{', '.join(missing_reference_roles)}"
        )

    comparison_desc = (
        f"step {comparison_step:06d}"
        if comparison_step is not None
        else "the provided reference sizes"
    )

    mismatches = []
    for role in sorted(expected_roles):
        current_path = current_files[role]
        current_size = os.path.getsize(current_path)
        comparison_size = reference_file_sizes[role]
        allowed_delta = _checkpoint_file_size_tolerance(role, comparison_size)
        if abs(current_size - comparison_size) > allowed_delta:
            mismatches.append(
                f"{role}: current={current_size} bytes ({os.path.basename(current_path)}), "
                f"previous={comparison_size} bytes, "
                f"allowed_delta={allowed_delta} bytes"
            )

    if mismatches:
        message = (
            f"Checkpoint file size validation failed for step {step:06d} against {comparison_desc}: "
            + "; ".join(mismatches)
        )
        logger.warning(message)
        raise ValueError(message)

    logger.info(
        "Validated checkpoint file sizes for step %06d against %s",
        step,
        comparison_desc,
    )
    return comparison_step


def delete_checkpoint_step(checkpoint_dir, step):
    if not os.path.isdir(checkpoint_dir):
        return []

    deleted_paths = []
    for entry in os.scandir(checkpoint_dir):
        if not entry.is_file():
            continue
        checkpoint_step = _checkpoint_step_from_filename(entry.name)
        if checkpoint_step != step:
            continue
        try:
            os.remove(entry.path)
        except FileNotFoundError:
            continue
        deleted_paths.append(entry.path)

    if deleted_paths:
        logger.warning(
            "Deleted %d checkpoint file(s) for failed step %06d",
            len(deleted_paths),
            step,
        )

    return sorted(deleted_paths)


def delete_old_checkpoints(checkpoint_dir, step, keep_steps=None):
    if not os.path.isdir(checkpoint_dir):
        return []

    keep_steps_set = set()
    if keep_steps is not None:
        for keep_step in keep_steps:
            if keep_step is None:
                continue
            keep_steps_set.add(int(keep_step))

    deleted_paths = []
    deleted_steps = set()
    for entry in os.scandir(checkpoint_dir):
        if not entry.is_file():
            continue
        checkpoint_step = _checkpoint_step_from_filename(entry.name)
        if checkpoint_step is None or checkpoint_step >= step or checkpoint_step in keep_steps_set:
            continue
        try:
            os.remove(entry.path)
        except FileNotFoundError:
            continue
        deleted_paths.append(entry.path)
        deleted_steps.add(checkpoint_step)

    if deleted_paths:
        logger.info(
            "Deleted %d checkpoint file(s) older than step %06d (steps: %s)",
            len(deleted_paths),
            step,
            ", ".join(f"{deleted_step:06d}" for deleted_step in sorted(deleted_steps)),
        )

    return sorted(deleted_paths)

def load_checkpoint(checkpoint_dir, step, device, load_optimizer=False, rank=0):
    # Load the model state
    model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
    model_data = torch.load(model_path, map_location=device)
    # Load the optimizer state if requested
    optimizer_data = None
    if load_optimizer:
        optimizer_path = _optimizer_shard_path(checkpoint_dir, step, rank)
        optimizer_data = torch.load(optimizer_path, map_location=device)
    # Load the metadata
    meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta_data = json.load(f)
    return model_data, optimizer_data, meta_data


def build_model(checkpoint_dir, step, device, phase, **kwargs):
    """
    A bunch of repetitive code to build a model from a given checkpoint.
    Returns:
    - base model - uncompiled, not wrapped in DDP
    - tokenizer
    - meta data saved during base model training
    """
    assert phase in ["train", "eval"], f"Invalid phase: {phase}"
    model_data, optimizer_data, meta_data = load_checkpoint(checkpoint_dir, step, device, load_optimizer=False)
    if device.type in {"cpu", "mps"}:
        # Convert bfloat16 tensors to float for CPU inference
        model_data = {
            k: v.float() if v.dtype == torch.bfloat16 else v
            for k, v in model_data.items()
        }
    # Hack: fix torch compile issue, which prepends all keys with _orig_mod.
    model_data = {k.removeprefix("_orig_mod."): v for k, v in model_data.items()}
    kwargs = _override_kappa_bias_values(model_data, kwargs)
    kwargs = _override_kappa_scale_values(model_data, kwargs)
    model_config_kwargs = meta_data["model_config"].copy()
    # Override model config with any kwargs provided whose values are not None
    model_config_kwargs.update({k: v for k, v in kwargs.items() if v is not None})
    _patch_missing_config_keys(model_config_kwargs)
    _infer_use_qwen3_dense_mlp(model_data, model_config_kwargs)
    _infer_kappa_bias(model_data, model_config_kwargs)
    log0(f"Building model with config: {model_config_kwargs}")
    model_config = GPTConfig(**model_config_kwargs)
    _patch_missing_keys(model_data, model_config)
    with torch.device("meta"):
        model = GPT(model_config)
    # Load the model state
    model.to_empty(device=device)
    model.init_weights() # note: this is dumb, but we need to init the rotary embeddings. TODO: fix model re-init
    model.load_state_dict(model_data, strict=True, assign=True)
    # Rehydrate non-persistent live gate-state buffers after meta -> to_empty construction.
    model.set_kappa_slope_max_scales(
        moe_kappa_slope_max_scale=getattr(model_config, "moe_kappa_slope_max_scale", None),
        dense_kappa_slope_max_scale=getattr(model_config, "dense_kappa_slope_max_scale", None),
    )
    # Put the model in the right training phase / mode
    if phase == "eval":
        model.eval()
    else:
        model.train()
    # Load the Tokenizer
    tokenizer = get_tokenizer()
    # Sanity check: compatibility between model and tokenizer
    assert tokenizer.get_vocab_size() == model_config_kwargs["vocab_size"], f"Tokenizer vocab size {tokenizer.get_vocab_size()} does not match model config vocab size {model_config_kwargs['vocab_size']}"
    return model, tokenizer, meta_data


def find_largest_model(checkpoints_dir):
    # attempt to guess the model tag: take the biggest model available
    model_tags = [f for f in os.listdir(checkpoints_dir) if os.path.isdir(os.path.join(checkpoints_dir, f))]
    if not model_tags:
        raise FileNotFoundError(f"No checkpoints found in {checkpoints_dir}")
    # 1) normally all model tags are of the form d<number>, try that first:
    candidates = []
    for model_tag in model_tags:
        match = re.match(r"d(\d+)", model_tag)
        if match:
            model_depth = int(match.group(1))
            candidates.append((model_depth, model_tag))
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]
    # 2) if that failed, take the most recently updated model:
    model_tags.sort(key=lambda x: os.path.getmtime(os.path.join(checkpoints_dir, x)), reverse=True)
    return model_tags[0]


def find_last_step(checkpoint_dir):
    # Look into checkpoint_dir and find model_<step>.pt with the highest step
    checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "model_*.pt"))
    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
    last_step = int(max(os.path.basename(f).split("_")[-1].split(".")[0] for f in checkpoint_files))
    return last_step

# -----------------------------------------------------------------------------
# convenience functions that take into account nanochat's directory structure

def load_model_from_dir(checkpoints_dir, device, phase, model_tag=None, step=None, **kwargs):
    if model_tag is None:
        # guess the model tag by defaulting to the largest model
        model_tag = find_largest_model(checkpoints_dir)
        log0(f"No model tag provided, guessing model tag: {model_tag}")
    checkpoint_dir = os.path.join(checkpoints_dir, model_tag)
    if step is None:
        # guess the step by defaulting to the last step
        step = find_last_step(checkpoint_dir)
    assert step is not None, f"No checkpoints found in {checkpoint_dir}"
    # build the model
    log0(f"Loading model from {checkpoint_dir} with step {step}")
    model, tokenizer, meta_data = build_model(checkpoint_dir, step, device, phase, **kwargs)
    return model, tokenizer, meta_data

def load_model(source, *args, **kwargs):
    model_dir = {
        "base": "base_checkpoints",
        "sft": "chatsft_checkpoints",
        "rl": "chatrl_checkpoints",
    }[source]
    base_dir = get_base_dir()
    checkpoints_dir = os.path.join(base_dir, model_dir)
    model, tokenizer, meta_data = load_model_from_dir(checkpoints_dir, *args, **kwargs)
    model.set_kappa_training_phase(source != "base")
    return model, tokenizer, meta_data
