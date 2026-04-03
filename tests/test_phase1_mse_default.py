import torch
import torch.nn.functional as F

from turboquant.kv_cache import TurboQuantKVCache
from turboquant.quantizer import (
    MSEQuantized,
    ProdQuantized,
    TurboQuantMSE,
    TurboQuantProd,
    quantized_key_nbytes,
)
from turboquant.store import CompressedKVStore


CPU = torch.device("cpu")


def _mean_cosine_similarity(x: torch.Tensor, y: torch.Tensor) -> float:
    x_flat = x.reshape(-1, x.shape[-1]).float()
    y_flat = y.reshape(-1, y.shape[-1]).float()
    return F.cosine_similarity(x_flat, y_flat, dim=-1).mean().item()


def test_mse_default_beats_qjl_cosine_similarity():
    torch.manual_seed(0)
    x = F.normalize(torch.randn(2048, 128), dim=-1)

    mse = TurboQuantMSE(dim=128, bits=3, device=CPU)
    prod = TurboQuantProd(dim=128, bits=3, device=CPU)

    mse_cos = _mean_cosine_similarity(x, mse.dequantize(mse.quantize(x)))
    prod_cos = _mean_cosine_similarity(x, prod.dequantize(prod.quantize(x)))

    assert mse_cos > prod_cos


def test_default_store_drops_qjl_storage_bytes():
    torch.manual_seed(1)
    key = torch.randn(8, 2, 128)
    value = torch.randn(8, 2, 128)

    default_store = CompressedKVStore(
        head_dim=128,
        num_kv_heads=2,
        key_bits=3,
        value_bits=2,
        device=CPU,
    )
    qjl_store = CompressedKVStore(
        head_dim=128,
        num_kv_heads=2,
        key_bits=3,
        value_bits=2,
        device=CPU,
        use_qjl=True,
    )

    default_store.append_chunk(key, value)
    qjl_store.append_chunk(key, value)

    default_flat = default_store.get_flat_cache()
    qjl_flat = qjl_store.get_flat_cache()

    assert isinstance(default_store.quantizer, TurboQuantMSE)
    assert isinstance(default_flat.key_q, MSEQuantized)
    assert isinstance(qjl_store.quantizer, TurboQuantProd)
    assert isinstance(qjl_flat.key_q, ProdQuantized)
    assert quantized_key_nbytes(default_flat.key_q) < quantized_key_nbytes(qjl_flat.key_q)


def test_explicit_qjl_path_still_works():
    torch.manual_seed(2)
    cache = TurboQuantKVCache(
        head_dim=64,
        key_bits=3,
        value_bits=2,
        value_group_size=32,
        buffer_size=1,
        device=CPU,
        use_qjl=True,
    )

    keys = torch.randn(1, 2, 4, 64)
    values = torch.randn(1, 2, 4, 64)
    query = torch.randn(1, 2, 1, 64)

    cache.prefill(keys, values)
    scores = cache.attention_scores(query)
    weights = torch.softmax(scores, dim=-1)
    output = cache.attend(weights)

    assert isinstance(cache.key_quantized, ProdQuantized)
    assert output.shape == (1, 2, 1, 64)
    assert torch.isfinite(output).all()
