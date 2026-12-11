"""
Configuration class for NanoMoE GPT models.
"""

from transformers import PretrainedConfig


class GPTConfig:    
    def __init__(
        self,
        sequence_len: int = 2048,
        vocab_size: int = 50304,  # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
        n_layer: int = 8,
        n_head: int = 12,
        n_kv_head: int = None,  # if None, n_kv_head = n_head
        n_embd: int = 768,
        # MoE-related configs
        n_exp: int = 64,  # if n_exp = 1 we just use regular MLP layers
        moe_top_k: int = 2,  # renamed from top_k to avoid conflict with generation top_k
        use_aux_loss: bool = True,  # apply auxiliary loss (from Switch Transformer) in router
        use_aux_free_load_balancing: bool = False,  # use DeepSeekV3 auxiliary-loss-free load balancing via expert-selection bias updates
        aux_free_load_balancing_bias_update_speed: float = 1e-3,  # DeepSeekV3 expert-bias update coefficient
        use_router_z_loss: bool = True,  # apply router z loss (from ST-MoE)
        z_loss_demean_logits: bool = True,  # fix router z loss bug by removing mean of logits
        z_loss_penalize_mean_logits: bool = True,  # penalize mean logits in router z loss
        use_kappa_swiglu: bool = False,  # add a learnable bias to Qwen3 expert gate activations after gate_proj and SiLU
        kappa_input: str = "router_probs",
        kappa_input_constant: float = 1.0,
        kappa_input_logit_norm_exponent: float = 0.5,
        separate_base_sft_kappa: bool = False,
        moe_kappa_slope_max_scale: float = 3.0,
        dense_kappa_slope_max_scale: float = 2.0,
        constant_kappa_bias_dense_layers: bool = False,
        global_kappa_param_granularity: str = "per-gate",
        disable_kappa_bias: bool = False,
        use_kappa_center: bool = False,
        kappa_dropout: float = 0.25,
        kappa_start_layer: int = 0,
        kappa_end_layer: int | None = None,
        log_implicit_gate_proj_bias: bool = False,
        gate_stats_threshold: float = 0.1,
        gate_stats_topk: int = 16,
        refresh_kappa_param_references: bool = False,
        refresh_kappa_bias_references: bool | None = None,
        use_noisy_top_k: bool = False,
        router_tie_noise_steps: int = 10,
        router_tie_noise_scale: float = 1e-6,
        router_weight_noise_prob: float = 0.0,
        router_weight_noise_std: float = 0.5,
        aux_loss_weight: float = 0.001,  # default setting from Switch Transformer (see top of page 8)
        # router z loss: around 160~200. So we use a very small weight to avoid overwhelming the main loss, and we also scale down gradients to router inputs when computing z loss to further stabilize training.
        router_z_loss_weight: float = 1e-5,  # Much smaller than the setting used in ST-MoE (see page 8 eq. 6)
        router_z_loss_input_grad_scale: float = 0.1,  # scale down gradients to router input when computing router z loss.
        train_capacity: float = 1,      # slightly smaller than 1.25, the default setting from ST-MoE (see top of page 6)
        eval_capacity: float = 8.0,     # 8.0 leads to better performance than 2.0 on CORE and ChatCORE, etc.
        min_capacity: int = 4,  # minimum batch size to send to any single expert
        moe_layer_stride: int = 1,  # one in every stride layers are converted to an MoE
        moe_start_layer: int = 2,  # layer index to start using MoE layers, if n_exp > 1
        num_moe_layers: int = -1,  # total number of MoE layers from moe_start_layer onward (-1 = all eligible layers)
        router_use_full_prec: bool = False,  # use float32 precision in the router
        use_qwen3_moe_mlp: bool = True,  # use Qwen3-style MoE MLPs
        use_qwen3_dense_mlp: bool = True,  # use Qwen3-style dense MLPs in non-MoE layers
        bilinear_mlp_moe: bool = False,  # disable SiLU gating in Qwen3-style MoE MLPs and use raw bilinear gating instead
        swiglu_norm_output: bool = False,
        swiglu_norm_reg: str | None = None,
        normbalanceloss_weight: float = 1e-3,
        # Sliding window attention pattern string, tiled across layers. Final layer always L.
        # Characters: L=long (full context), S=short (half context)
        # Examples: "L"=all full context, "SL"=alternating, "SSL"=two short then one long
        window_pattern: str = "SSSL",
        total_ut_steps: int = 1,
        ut_everypass_ntp: bool = True,
        ut_detach: bool = False,
        ut_source: int = -1,
        ut_destination: int = 0,
        activation_checkpointing: bool = False,
        activation_offload: bool = False,
        loss_chunk_tokens: int | None = None,
        loss_recompute_backward: bool = False,
        # Qwen4 Per-Layer Embedding (PLE) hashed n-gram module (optional, disabled by default)
        ple_layer_ids: list[int] | None = None,
        ple_embed_dim: int | None = None,
        ple_conv_kernel_size: int = 4,
        ngram_size: int = 3,
        heads_per_ngram: int = 8,
        ngram_vocab_size_base: int = 65536,
        make_ngram_vocab_size_divisible_by: int = 128,
        ple_seed: int = 1234,
        ple_eos_token_id: int | None = None,
        debug: bool = False,
        **kwargs,
    ):        
        self.sequence_len = sequence_len
        self.vocab_size = vocab_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_kv_head = n_kv_head if n_kv_head is not None else n_head
        self.n_embd = n_embd
        self.num_hidden_layers = n_layer    # For compatibility with lm-eval
        self.num_attention_heads = n_head   # For compatibility with lm-eval
        self.hidden_size = n_embd           # For compatibility with lm-eval
        self.n_exp = n_exp
        self.moe_top_k = moe_top_k  # Store with moe_ prefix to avoid HF generation conflict
        self.use_aux_loss = use_aux_loss
        self.use_aux_free_load_balancing = use_aux_free_load_balancing
        self.aux_free_load_balancing_bias_update_speed = aux_free_load_balancing_bias_update_speed
        self.use_router_z_loss = use_router_z_loss
        self.z_loss_demean_logits = z_loss_demean_logits
        self.z_loss_penalize_mean_logits = z_loss_penalize_mean_logits
        self.use_kappa_swiglu = bool(use_kappa_swiglu)
        self.separate_base_sft_kappa = bool(separate_base_sft_kappa)
        valid_kappa_inputs = {"top_logits", "router_probs", "constant"}
        if kappa_input not in valid_kappa_inputs:
            raise ValueError(
                "kappa_input must be one of "
                f"{sorted(valid_kappa_inputs)}, got {kappa_input!r}"
            )
        if kappa_input == "constant" and kappa_input_constant is None:
            raise ValueError(
                "kappa_input_constant must be set when kappa_input='constant'"
            )
        self.constant_kappa_bias_dense_layers = bool(constant_kappa_bias_dense_layers)
        self.kappa_input = kappa_input
        self.kappa_input_constant = (
            None if kappa_input_constant is None else float(kappa_input_constant)
        )
        if kappa_input_logit_norm_exponent is None:
            resolved_kappa_input_logit_norm_exponent = 0.0
        else:
            resolved_kappa_input_logit_norm_exponent = float(kappa_input_logit_norm_exponent)
        if resolved_kappa_input_logit_norm_exponent < 0.0:
            raise ValueError(
                "kappa_input_logit_norm_exponent must be >= 0, got "
                f"{resolved_kappa_input_logit_norm_exponent}"
            )
        self.kappa_input_logit_norm_exponent = resolved_kappa_input_logit_norm_exponent
        self.moe_kappa_slope_max_scale = float(moe_kappa_slope_max_scale)
        self.dense_kappa_slope_max_scale = float(dense_kappa_slope_max_scale)
        valid_kappa_bias_granularities = {"per-gate", "per-expert", "per-layer", "global"}
        if global_kappa_param_granularity not in valid_kappa_bias_granularities:
            raise ValueError(
                "global_kappa_param_granularity must be one of "
                f"{sorted(valid_kappa_bias_granularities)}, got {global_kappa_param_granularity!r}"
            )
        self.global_kappa_param_granularity = global_kappa_param_granularity
        self.disable_kappa_bias = bool(disable_kappa_bias)
        self.use_kappa_center = bool(use_kappa_center)
        self.kappa_dropout = float(kappa_dropout)
        if not (0.0 <= self.kappa_dropout <= 1.0):
            raise ValueError(
                f"kappa_dropout must be in [0.0, 1.0], got {kappa_dropout}"
            )
        self.kappa_start_layer = int(kappa_start_layer)
        if self.kappa_start_layer < 0:
            raise ValueError(
                f"kappa_start_layer must be >= 0, got {kappa_start_layer}"
            )
        self.kappa_end_layer = None if kappa_end_layer is None else int(kappa_end_layer)
        self.log_implicit_gate_proj_bias = bool(log_implicit_gate_proj_bias)
        self.gate_stats_threshold = float(gate_stats_threshold)
        self.gate_stats_topk = int(gate_stats_topk)
        if self.gate_stats_topk <= 0:
            raise ValueError(f"gate_stats_topk must be > 0, got {gate_stats_topk}")
        self.refresh_kappa_param_references = bool(
            refresh_kappa_param_references or refresh_kappa_bias_references
        )
        self.use_noisy_top_k = use_noisy_top_k
        self.router_tie_noise_steps = int(router_tie_noise_steps)
        self.router_tie_noise_scale = float(router_tie_noise_scale)
        if self.router_tie_noise_steps < 0:
            raise ValueError("router_tie_noise_steps must be >= 0")
        if self.router_tie_noise_scale < 0.0:
            raise ValueError("router_tie_noise_scale must be >= 0")
        if not 0.0 <= router_weight_noise_prob <= 1.0:
            raise ValueError("router_weight_noise_prob must be in [0, 1]")
        if not 0.0 <= router_weight_noise_std < float('inf'):
            raise ValueError("router_weight_noise_std must be finite and >= 0")
        self.router_weight_noise_prob = router_weight_noise_prob
        self.router_weight_noise_std = router_weight_noise_std
        self.aux_loss_weight = aux_loss_weight
        self.router_z_loss_weight = router_z_loss_weight
        self.router_z_loss_input_grad_scale = router_z_loss_input_grad_scale
        self.train_capacity = train_capacity
        self.eval_capacity = eval_capacity
        self.min_capacity = min_capacity
        self.moe_layer_stride = moe_layer_stride
        self.moe_start_layer = moe_start_layer
        if int(num_moe_layers) < -1:
            raise ValueError(f"num_moe_layers must be >= -1, got {num_moe_layers}")
        self.num_moe_layers = int(num_moe_layers)
        self.router_use_full_prec = router_use_full_prec
        self.use_qwen3_moe_mlp = use_qwen3_moe_mlp
        self.use_qwen3_dense_mlp = bool(use_qwen3_dense_mlp)
        self.bilinear_mlp_moe = bool(bilinear_mlp_moe)
        if swiglu_norm_reg is None and swiglu_norm_output:
            swiglu_norm_reg = 'RMSNorm'
        if swiglu_norm_reg in ('None', 'zerosum-kappa'):
            swiglu_norm_reg = None
        if swiglu_norm_reg not in (None, 'RMSNorm', 'normbalanceloss'):
            raise ValueError(f"Unsupported SwiGLU normalization/regularization mode: {swiglu_norm_reg!r}")
        if not 0 <= normbalanceloss_weight < float('inf'):
            raise ValueError("Norm balance loss weight must be finite and nonnegative")
        self.swiglu_norm_reg = swiglu_norm_reg
        self.swiglu_norm_output = swiglu_norm_reg == 'RMSNorm'
        self.normbalanceloss_weight = normbalanceloss_weight
        self.window_pattern = window_pattern
        self.total_ut_steps = int(total_ut_steps)
        if self.total_ut_steps <= 0:
            raise ValueError(f"total_ut_steps must be > 0, got {total_ut_steps}")
        self.ut_everypass_ntp = bool(ut_everypass_ntp)
        self.ut_detach = bool(ut_detach)
        if self.ut_detach and not self.ut_everypass_ntp:
            raise ValueError("ut_detach requires ut_everypass_ntp")
        self.ut_source = int(ut_source)
        self.ut_destination = int(ut_destination)
        for name, layer_idx in (
            ("ut_source", self.ut_source),
            ("ut_destination", self.ut_destination),
        ):
            if self.total_ut_steps > 1 and not -self.n_layer <= layer_idx < self.n_layer:
                raise ValueError(
                    f"{name} must index one of {self.n_layer} layers, got {layer_idx}"
                )
        self.activation_checkpointing = bool(activation_checkpointing)
        self.activation_offload = bool(activation_offload)
        if self.activation_checkpointing and self.activation_offload:
            raise ValueError("activation_checkpointing and activation_offload are mutually exclusive")
        self.loss_chunk_tokens = None if loss_chunk_tokens is None else int(loss_chunk_tokens)
        self.loss_recompute_backward = bool(loss_recompute_backward)
        self.ple_layer_ids = (
            [] if ple_layer_ids is None else sorted(set(int(layer_id) for layer_id in ple_layer_ids))
        )
        self.ple_embed_dim = self.n_embd if ple_embed_dim is None else int(ple_embed_dim)
        self.ple_conv_kernel_size = int(ple_conv_kernel_size)
        self.ngram_size = int(ngram_size)
        self.heads_per_ngram = int(heads_per_ngram)
        self.ngram_vocab_size_base = int(ngram_vocab_size_base)
        self.make_ngram_vocab_size_divisible_by = int(make_ngram_vocab_size_divisible_by)
        self.ple_seed = int(ple_seed)
        self.ple_eos_token_id = None if ple_eos_token_id is None else int(ple_eos_token_id)
        if self.ple_layer_ids:
            invalid_ple_layers = [
                layer_id for layer_id in self.ple_layer_ids if not (0 <= layer_id < self.n_layer)
            ]
            if invalid_ple_layers:
                raise ValueError(
                    f"ple_layer_ids must contain 0-indexed ids in [0, {self.n_layer - 1}], "
                    f"got {invalid_ple_layers}"
                )
            if self.ngram_size < 2:
                raise ValueError(f"ngram_size must be >= 2 when PLE is enabled, got {self.ngram_size}")
            if self.heads_per_ngram < 1:
                raise ValueError(f"heads_per_ngram must be >= 1 when PLE is enabled, got {self.heads_per_ngram}")
            ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
            if self.ple_embed_dim <= 0 or self.ple_embed_dim % ngram_heads != 0:
                raise ValueError(
                    "ple_embed_dim must be positive and divisible by (ngram_size - 1) * heads_per_ngram: "
                    f"{self.ple_embed_dim} % {ngram_heads} != 0"
                )
            if self.ple_conv_kernel_size < 1:
                raise ValueError(f"ple_conv_kernel_size must be >= 1, got {self.ple_conv_kernel_size}")
            if self.ngram_vocab_size_base < 2:
                raise ValueError(f"ngram_vocab_size_base must be >= 2, got {self.ngram_vocab_size_base}")
            if self.make_ngram_vocab_size_divisible_by < 1:
                raise ValueError(
                    "make_ngram_vocab_size_divisible_by must be >= 1, "
                    f"got {self.make_ngram_vocab_size_divisible_by}"
                )
        self.debug = debug
        