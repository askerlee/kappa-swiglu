import pytest
import torch

from nanochat.common import cast_model_parameters
from nanochat.configuration_nanomoe_gpt import GPTConfig
from nanochat.engine import KVCache
from nanochat.gpt import GPT, Qwen4NGramEmbedding, Qwen4PLELayer


def _make_ple_config(**overrides):
    defaults = dict(
        sequence_len=32,
        vocab_size=64,
        n_layer=3,
        n_head=4,
        n_kv_head=4,
        n_embd=32,
        n_exp=1,
        window_pattern="L",
        ple_layer_ids=[0, 2],
        ple_embed_dim=16,
        ple_conv_kernel_size=3,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=31,
        make_ngram_vocab_size_divisible_by=8,
        ple_seed=1234,
        ple_eos_token_id=0,
    )
    defaults.update(overrides)
    return GPTConfig(**defaults)


def test_ple_disabled_by_default():
    config = GPTConfig(
        sequence_len=32,
        vocab_size=64,
        n_layer=2,
        n_head=4,
        n_embd=32,
        n_exp=1,
        window_pattern="L",
    )
    assert config.ple_layer_ids == []
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    assert all(block.ple is None for block in model.transformer.h)
    counts = model.num_scaling_params()
    assert counts["ple_embeds"] == 0


def test_ple_config_validation():
    with pytest.raises(ValueError, match="ple_layer_ids"):
        _make_ple_config(ple_layer_ids=[3])
    with pytest.raises(ValueError, match="ngram_size"):
        _make_ple_config(ngram_size=1)
    with pytest.raises(ValueError, match="divisible"):
        _make_ple_config(ple_embed_dim=15, ngram_size=3, heads_per_ngram=2)
    with pytest.raises(ValueError, match="ple_conv_kernel_size"):
        _make_ple_config(ple_conv_kernel_size=0)


def test_ple_meta_init_and_distinct_primes():
    config = _make_ple_config()
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()

    assert isinstance(model.transformer.h[0].ple, Qwen4PLELayer)
    assert model.transformer.h[1].ple is None
    assert isinstance(model.transformer.h[2].ple, Qwen4PLELayer)

    ple0 = model.transformer.h[0].ple
    ple2 = model.transformer.h[2].ple
    assert ple0.ple_embedding.head_vocab_sizes == [31, 37, 41, 43]
    assert ple2.ple_embedding.head_vocab_sizes == [47, 53, 59, 61]
    assert not torch.equal(
        ple0.ple_embedding.layer_multipliers, ple2.ple_embedding.layer_multipliers
    )
    assert torch.all(ple0.ple_embedding.layer_multipliers % 2 == 1)
    assert torch.count_nonzero(ple0.conv1d.weight) == 0
    assert torch.count_nonzero(ple0.norm_key.weight) == 0
    assert torch.count_nonzero(ple0.norm_query.weight) == 0
    assert torch.count_nonzero(ple0.norm_conv.weight) == 0


def test_ple_ngram_boundary_isolation():
    config = _make_ple_config(ple_eos_token_id=0)
    emb = Qwen4NGramEmbedding(config, embedding_dim=config.ple_embed_dim, layer_idx=0, ple_layer_index=0)
    # Sequence with a boundary token 0 separating two documents.
    # Changing tokens before the boundary must NOT change embeddings after the boundary.
    seq_a = torch.tensor([[5, 6, 7, 0, 11, 12, 13]], dtype=torch.long)
    seq_b = torch.tensor([[21, 22, 23, 0, 11, 12, 13]], dtype=torch.long)
    out_a = emb(seq_a)
    out_b = emb(seq_b)
    assert torch.equal(out_a[:, 4:], out_b[:, 4:])
    assert not torch.equal(out_a[:, :3], out_b[:, :3])


@pytest.mark.parametrize("matrix_optimizer", ["muon", "aurora"])
def test_ple_forward_backward_and_optimizer_grouping(matrix_optimizer):
    torch.manual_seed(0)
    config = _make_ple_config(n_exp=4, moe_start_layer=1)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()

    optimizer = model.setup_optimizer(matrix_optimizer=matrix_optimizer)

    adamw_param_ids = {
        id(p)
        for group in optimizer.param_groups
        if group["kind"] == "adamw"
        for p in group["params"]
    }
    matrix_param_ids = {
        id(p)
        for group in optimizer.param_groups
        if group["kind"] == matrix_optimizer
        for p in group["params"]
    }
    for layer_idx in config.ple_layer_ids:
        ple = model.transformer.h[layer_idx].ple
        assert id(ple.ple_embedding.ngram_embedding.weight) in adamw_param_ids
        assert id(ple.conv1d.weight) in adamw_param_ids
        assert id(ple.norm_key.weight) in adamw_param_ids
        assert id(ple.norm_query.weight) in adamw_param_ids
        assert id(ple.norm_conv.weight) in adamw_param_ids
        assert id(ple.key_proj.weight) in matrix_param_ids
        assert id(ple.value_proj.weight) in matrix_param_ids

    # Scaling params & FLOPs exclude ngram_embedding lookup table
    counts = model.num_scaling_params()
    expected_ple_embeds = sum(
        model.transformer.h[i].ple.ple_embedding.ngram_embedding.weight.numel()
        for i in config.ple_layer_ids
    )
    assert counts["ple_embeds"] == expected_ple_embeds
    assert counts["total"] == sum(p.numel() for p in model.parameters())
    assert model.estimate_flops() > 0

    idx = torch.randint(0, config.vocab_size, (2, 12), dtype=torch.long)
    targets = torch.randint(0, config.vocab_size, (2, 12), dtype=torch.long)
    valid_token_mask = torch.ones((2, 12), dtype=torch.bool)
    valid_token_mask[0, -2:] = False

    loss, _ = model(idx, targets=targets, valid_token_mask=valid_token_mask)
    loss.backward()
    for layer_idx in config.ple_layer_ids:
        ple = model.transformer.h[layer_idx].ple
        assert ple.ple_embedding.ngram_embedding.weight.grad is not None
        assert ple.key_proj.weight.grad is not None
        assert ple.value_proj.weight.grad is not None
        assert ple.conv1d.weight.grad is not None

    optimizer.step()
    model.zero_grad(set_to_none=True)


def test_ple_kv_cache_matches_full_forward():
    torch.manual_seed(42)
    config = _make_ple_config(ple_eos_token_id=0)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    # Give conv1d non-zero weights so causal conv state caching is exercised
    with torch.no_grad():
        for layer_idx in config.ple_layer_ids:
            model.transformer.h[layer_idx].ple.conv1d.weight.normal_(0.0, 0.1)
    model.eval()

    # Include an EOS/BOS boundary token inside the prompt and inside decoded tokens
    tokens = torch.tensor([[3, 7, 0, 11, 15, 2, 0, 9, 14, 19]], dtype=torch.long)

    with torch.no_grad():
        full_logits = model(tokens)

        # Prefill first 5 tokens with batch=1, replicate to batch=2, then decode remaining tokens
        kv_prefill = KVCache(
            batch_size=1,
            num_heads=config.n_kv_head,
            seq_len=tokens.shape[1],
            head_dim=config.n_embd // config.n_head,
            num_layers=config.n_layer,
            device="cpu",
            dtype=torch.float32,
        )
        prefill_logits = model(tokens[:, :5], kv_cache=kv_prefill)
        torch.testing.assert_close(prefill_logits, full_logits[:, :5], atol=1e-5, rtol=1e-5)

        kv_decode = KVCache(
            batch_size=2,
            num_heads=config.n_kv_head,
            seq_len=tokens.shape[1],
            head_dim=config.n_embd // config.n_head,
            num_layers=config.n_layer,
            device="cpu",
            dtype=torch.float32,
        )
        kv_decode.prefill(kv_prefill)

        for pos in range(5, tokens.shape[1]):
            step_ids = tokens[:, pos : pos + 1].expand(2, 1)
            step_logits = model(step_ids, kv_cache=kv_decode)
            expected = full_logits[:, pos : pos + 1].expand(2, 1, -1)
            torch.testing.assert_close(step_logits, expected, atol=1e-5, rtol=1e-5)


def test_ple_cast_model_parameters_embedding_dtype():
    config = _make_ple_config()
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    cast_model_parameters(model, torch.bfloat16, embedding_dtype=torch.bfloat16)
    for layer_idx in config.ple_layer_ids:
        ple = model.transformer.h[layer_idx].ple
        assert ple.ple_embedding.ngram_embedding.weight.dtype == torch.bfloat16
        assert ple.norm_key.weight.dtype == torch.float32
        assert ple.norm_query.weight.dtype == torch.float32
        assert ple.norm_conv.weight.dtype == torch.float32
