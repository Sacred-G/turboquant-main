---
trigger: always_on
---

# TurboQuant Enhancement Prompt — Single-GPU Model Capacity Maximization

## Context for the AI

You are working on the `0xSero/turboquant` repository — a Python/Triton implementation of Google's TurboQuant KV cache compression paper (ICLR 2026, arXiv:2504.19874) integrated with vLLM. The goal is to make this implementation more robust so users can run **bigger models on a single GPU** by squeezing maximum VRAM savings from KV cache compression.

### Current Repo Structure

```
turboquant/
  __init__.py
  codebook.py          # Lloyd-Max optimal scalar quantizer for Beta distribution
  codebooks/           # Pre-generated codebook files (d=128/256, bits 2/3/4)
  rotation.py          # Random orthogonal rotation + QJL projection matrices
  quantizer.py         # TurboQuantMSE + TurboQuantProd (Algorithms 1 & 2 from paper)
  kv_cache.py          # KV cache manager with value bit-packing
  capture.py           # Modular KV capture hooks for attention layers
  store.py             # Compressed KV store (quantize + append + flat cache)
  score.py             # Attention scoring from compressed keys
  integration/
    vllm.py            # vLLM adapter (monkey-patch, free_kv_cache, hybrid decode)
  triton_kernels.py    # 3 fused Triton kernels for decode attention
  vllm_attn_backend.py # Thin shim delegating to integration/vllm.py
  validate_paper.py    # 9 tests validating Theorems 1-3
  audit_claims.py      # Adversarial audit of all claims
  test_modular.py      # 19 modular architecture tests
  test_turboquant.py   # 7 core quantizer tests
proof.py               # A/B benchmark (baseline vs TQ, separate processes)
setup.py               # pip install -e .
test_triton_kernels.py # Triton kernel tests
```

### Current Behavior

- Compression: 3-bit keys, 2-bit values → ~198 bytes/token vs 512 bytes/token (bf16) = 2.6x compression per full-attention layer
- Prefill uses vLLM's standard paged KV cache, then TQ compresses and frees the paged tensors after prefill (Iteration 5 approach — `free_kv_cache` replaces paged tensors with 1-byte dummies)
- Hybrid decode dequantizes ALL compressed history to float32 before computing attention — the fused Triton path exists but is NOT used in the hybrid decode path yet
- Only hooks onto full-attention layers (linear-attention/Mamba layers are untouched)
- Uses `TurboQuantProd` (with QJL residual) for keys and `TurboQuantMSE` for values
- 2-bit values cause cos_sim=0.94 degradation; 4-bit values give cos_sim=0.997
- Tested on multi-GPU setups (4x RTX 3090, single RTX 5090) with vLLM 0.17-0.18

### Known Limitations (from README)

1. Prefill still allocates full paged KV cache before TQ can free it
2. Decode dequantizes all history to float32 (transient VRAM spike)
3. Fixed 3-bit K / 2-bit V — no per-model adaptation
4. No outlier channel handling
5. No residual windowing (recent tokens in fp16)
6. QJL residual correction still included despite community consensus it hurts
7. No CPU/NVMe offload tier for oldest compressed blocks
8. Zero-allocation attempted but failed (vLLM hardcodes unified_kv_cache_update)

---

## Implementation Plan — 7 Phases

Implement these changes **in order**. Each phase should be a self-contained commit with updated tests. Read each file fully before modifying it. Preserve all existing tests and add new ones for each feature.

---

### Phase 1: Drop QJL, Switch to MSE-Only (Low Risk, Immediate Win)

**Why:** Six independent teams confirmed QJL hurts KV cache quality because softmax exponentially amplifies QJL's variance. MSE-only has biased inner products but lower variance — and lower variance wins after softmax. This is a free quality win that also reduces per-token storage (no sign bits needed).

**Files to modify:**
- `turboquant/quantizer.py` — Make `TurboQuantMSE` the default for BOTH keys and values. Keep `TurboQuantProd` available as an option but not the default path.
- `turboquant/store.py` — Remove QJL sign bit storage from the default compressed format. Reduce per-token byte count accordingly.
- `turboquant/kv_cache.py` — Update any references that route keys through `TurboQuantProd`.
- `turboquant/score.py` — Update attention scoring to use MSE-only dequantization path (no QJL correction during dot product).

**Tests to add:**
- Verify cos_sim improves vs the QJL path on random vectors
- Verify per-token byte count is reduced
- Verify backward compatibility (TurboQuantProd still works when explicitly selected)

---

### Phase 2: Outlier-Aware Mixed Precision (Medium Risk, Significant Quality Win)

**Why:** 5-20% of K channels have 10-100x larger RMS than median (especially Layer 0). Quantization error scales with norm squared, so these outlier channels dominate quality loss. Storing outliers at 8-bit while quantizing the rest at 3-bit achieves much better fidelity at only ~0.1-0.5 bits average overhead.

**New file:** `turboquant/outlier_detector.py`

```python
class OutlierDetector:
    """
    Detect outlier channels during the first N tokens of prefill.
    
    Algorithm:
    1. Accumulate per-channel RMS statistics over first `calibration_tokens` tokens
    2. Identify channels where RMS > `threshold_multiplier` * median_rms
    3. Return a boolean mask of outlier channels per layer
    
    These channels bypass rotation+quantize and are stored at 8-bit.
    """
    def __init__(self, calibration_tokens=128, threshold_multiplier=10.0):
        ...
    
    def update(self, layer_idx: int, kv_tensor: torch.Tensor):
        """Feed a new KV tensor during prefill calibration."""
        ...
    
    def get_outlier_mask(self, layer_idx: int) -> torch.Tensor:
        """Returns boolean mask [head_dim] — True for outlier channels."""
        ...
```

**Files to modify:**
- `turboquant/quantizer.py` — Accept an `outlier_mask` parameter. For masked channels: skip rotation, store raw values at 8-bit. For non-masked channels: standard TurboQuantMSE path.
- `turboquant/kv_cache.py` — Store outlier channels separately (8-bit tensor) alongside the compressed indices.
- `turboquant/store.py` — Update compressed format to include outlier storage.
- `turboquant/capture.py` — Wire up the OutlierDetector during prefill hooks. After `calibration_tokens`, freeze the mask and switch to the mixed-precision quantize path.

**Tests to add:**
- Verify outlier detection identifies known-outlier synthetic channels
- Verify mixed-precision cos_sim > pure 3-bit cos_sim on real model KV tensors
- Verify outlier mask is frozen after calibration window

---

### Phase 3: Asymmetric K/V Bit Allocation (Medium Risk, Major Quality Win)

**Why:** Modern LLMs have dramatically different K vs V magnitudes. K/V norm ratios range from 10x to 1000x+. Since quantization error scales with norm squared, K needs more bits than V. A fixed 3/2 split is wasteful on many models.

**New file:** `turboquant/bit_allocator.py`

```python
class AdaptiveBitAllocator:
    """
    Profile K/V norm ratios during early prefill and select optimal bit allocation.
    
    Heuristic (from scos-lab benchmarks):
    - K/V ratio < 10x  → 3-bit K, 2-bit V (current default)
    - K/V ratio 10-60x → 4-bit K, 2-bit V
    - K/V ratio > 100x → 5-bit K, 2-bit V (or 4-bit K, 3-bit V)
    
    Also accepts manual override via config.
    """
    def __init__(self, default_k_bits=3, default_v_bits=2, auto_detect=True):
        ...
    
    def profile(self, layer_idx: int, k_tensor: torch.Tensor, v_tensor: torch.Tensor):
        """Feed K/V tensors during early prefill for norm ratio estimation."""
        ...
    
    def get_bits(self, layer_idx: int) -> tuple[int, int]:
        """Returns (k_bits, v_bits) for the given layer."""
        ...
```

**Files to modify:**
- `turboquant/quantizer.py` — Accept `bits` parameter dynamically per-call instead of hardcoded.
- `turboquant/codebook.py` — Ensure codebooks for 4-bit and 5-bit are available (check `codebooks/` directory, generate if missing).
- `turboquant/store.py` — Store the bit allocation per layer in the compressed format header so decode knows how to unpack.
- `turboquant/kv_cache.py` — Wire up the BitAllocator alongside OutlierDetector during prefill.

**Tests to add:**
- Verify auto-detection produces correct bit allocations for known K/V ratios
- Verify 4-bit K codebook produces lower distortion than 3-bit on high-norm vectors
- Verify manual override works
- Benchmark: compare quality at iso-compression-ratio between adaptive and fixed allocation

---

### Phase 4: Residual Windowing — Recent Tokens in fp16 (Low Risk, Quality Safety Net)

**Why:** Attention naturally concentrates on recent tokens. Keeping the most recent N tokens (default: 256) in full fp16 and only TQ-compressing older tokens protects quality where it matters most. The VRAM overhead of a small fp16 window is negligible compared to savings on the long tail.

**Files to modify:**
- `turboquant/kv_cache.py` — Add a `residual_window_size` parameter (default 256). Maintain a ring buffer of the last N tokens in fp16. When the ring buffer is full, the oldest token gets TQ-compressed and appended to the compressed store.
- `turboquant/store.py` — Update `append()` to accept tokens evicted from the residual window rather than directly from prefill.
- `turboquant/score.py` — During attention scoring, concatenate: (1) decompressed TQ scores for old tokens + (2) exact fp16 scores for windowed tokens.
- `turboquant/triton_kernels.py` — If modifying the fused decode kernel, ensure it handles the split between compressed and fp16 regions.

**Config addition:**
```python
# In a new turboquant/config.py or at top of kv_cache.py
RESIDUAL_WINDOW_SIZE = 256  # tokens kept in fp16, 0 to disable
```

**Tests to add:**
- Verify tokens cycle through the ring buffer correctly
- Verify evicted tokens appear in compressed store with correct content
- Verify attention output matches full-fp16 baseline for prompts shorter than window size
- Verify quality improvement on needle-in-haystack with window enabled

---

### Phase 5: Fused Triton Decode — Compute on Compressed Data (High Risk, Major VRAM Win)

**Why:** The hybrid decode path currently dequantizes ALL compressed history to float32 before attention. This creates a massive transient VRAM spike that can OOM on a single GPU at long contexts. The paper describes fused kernels that compute dot products directly on quantized indices. This eliminates the transient allocation entirely.

**Files to modify:**
- `turboquant/triton_kernels.py` — Implement a fused `compressed_attention_kernel` that:
  1. Loads compressed key indices (3-bit packed) in tiles
  2. Looks up codebook centroids in shared memory
  3. Applies inverse rotation to reconstruct key vectors in registers (not global memory)
  4. Computes Q·K^T dot products in registers
  5. Applies softmax
  6. Loads compressed value indices (2-bit packed), dequantizes in registers
  7. Computes weighted sum for output
  
  Key constraint: the codebook is small (8 or 16 entries per bitwidth) — it fits entirely in shared memory. The rotation matrix is per-layer and can be loaded once per attention head.

- `turboquant/score.py` — Add a `fused=True` path that calls the new kernel instead of decompress→matmul.
- `integration/vllm.py` — Route decode through the fused path when available.

**Fallback:** Keep the existing decompress-then-compute path as `fused=False` default. The fused kernel can be opt-in until validated.

**Tests to add:**
- Verify fused kernel output matches decompress-then-compute output within tolerance (atol=1e-3)
- Benchmark VRAM peak during decode with fused vs non-fused
- Benchmark throughput (tok/s) with fused vs non-fused

---

### Phase 6: Sparse V Decoding — Skip Low-Weight Positions (Medium Risk, Decode Speedup)

**Why:** TheTom/turboquant_plus demonstrated +22.8% decode speed at 32K context by skipping V dequantization for positions with near-zero attention weight — with zero measurable PPL change. On a single GPU this reduces both compute and transient memory.

**New file:** `turboquant/sparse_v.py`

```python
class SparseVDecoder:
    """
    After computing attention weights (Q·K^T → softmax), identify positions
    where attention weight < threshold and skip V dequantization for those positions.
    
    Algorithm:
    1. Compute attention scores normally (using compressed K path from Phase 5)
    2. Apply softmax to get attention weights
    3. Create a sparse mask: positions where weight > threshold (default: 1e-4)
    4. Only dequantize V for masked positions
    5. Compute weighted sum using only the sparse subset
    
    The threshold is attention-gated: it adapts based on the attention distribution
    for each query head, not a fixed global threshold.
    """
    def __init__(self, min_threshold=1e-4, top_k_fallback=None):
        ...
```

**Files to modify:**
- `turboquant/score.py` — After softmax, apply sparse mask before V dequantization.
- `turboquant/triton_kernels.py` — If fused kernel from Phase 5 is implemented, add sparse V variant.

**Tests to add:**
- Verify sparse V output matches dense V output within tolerance on synthetic attention patterns
- Verify speedup on sequences > 4K tokens
- Verify no quality degradation on needle-in-haystack

---

### Phase 7: CPU Offload Tier for Oldest Compressed Blocks (Medium Risk, Extreme Capacity Win)

**Why:** For truly large models on a single GPU, adding an offload tier where the oldest compressed TQ blocks move to pinned CPU memory lets you trade latency for capacity. Since TQ data is already 2.6x+ compressed, the offloaded data is much smaller than raw bf16. Prefetching ahead during decode can hide PCIe latency.

**New file:** `turboquant/offload.py`

```python
class TieredKVStore:
    """
    Two-tier KV store:
    - Hot tier: GPU memory (most recent compressed blocks)
    - Cold tier: Pinned CPU memory (oldest compressed blocks)
    
    When GPU tier exceeds `gpu_budget_mb`, oldest blocks migrate to CPU.
    During decode, prefetch the next N blocks from CPU→GPU asynchronously
    using a CUDA stream to overlap with compute.
    """
    def __init__(self, gpu_budget_mb=2048, prefetch_blocks=4):
        ...
    
    def append(self, compressed_block):
        """Add a new compressed block. Evict oldest to CPU if over budget."""
        ...
    
    def get_range(self, start_token: int, end_token: int) -> torch.Tensor:
        """Retrieve compressed blocks, prefetching from CPU if needed."""
        ...
```

**Files to modify:**
- `turboquant/store.py` — Replace flat storage with `TieredKVStore` when offload is enabled.
- `turboquant/kv_cache.py` — Add `offload_enabled` and `gpu_budget_mb` config parameters.
- `integration/vllm.py` — Ensure the offload tier interacts correctly with vLLM's memory management (don't let vLLM's allocator claim the freed GPU memory before TQ can use it).

**Tests to add:**
- Verify blocks migrate to CPU when budget exceeded
- Verify prefetched blocks match original data
- Verify no data loss during tier migration
- Benchmark: latency impact of CPU tier at various context lengths

---

## Implementation Guidelines

1. **Read each file fully before modifying it.** Understand the existing patterns, especially how `capture.py` hooks into attention layers, how `store.py` manages the flat compressed buffer, and how `integration/vllm.py` does the monkey-patching.

2. **Preserve backward compatibility.** All new features should be off-by-default or configurable. The existing `proof.py` benchmark must still work unmodified.

3. **Create a unified config.** Consider adding a `turboquant/config.py` dataclass:
   ```python
   @dataclass
   class TQConfig:
       k_bits: int = 3
       v_bits: int = 2
       use_qjl: bool = False          # Phase 1: default off
       outlier_detection: bool = True  # Phase 2
       outlier_threshold: float = 10.0
       calibration_tokens: int = 128
       auto_bit_allocation: bool = True  # Phase 3
       residual_window_size: int = 256   # Phase 4, 0 to disable
       fused_decode: bool = False        # Phase 5, opt-in
       sparse_v: bool = True             # Phase 6
       sparse_v_threshold: float = 1e-4
       offload_enabled: bool = False     # Phase 7
       gpu_budget_mb: int = 2048
       prefetch_blocks: int = 4
   ```

4. **Test on a single GPU first.** The whole point is single-GPU viability. Use a model that's tight on VRAM (e.g., a 7B bf16 on a 24GB card, or a 13B quantized model) to validate each phase actually reduces peak VRAM.

5. **Measure everything.** After each phase, run `proof.py` (modified to report peak VRAM via `torch.cuda.max_memory_allocated()`) and compare against baseline. Track: peak VRAM, cos_sim, tok/s, and output quality.

6. **Reference implementations to study:**
   - `scos-lab/turboquant` — outlier detection + mixed precision + K/V norm ratio analysis
   - `TheTom/turboquant_plus` — Sparse V decoding implementation + asymmetric K/V configs
   - `tonbistudio/turboquant-pytorch` — confirmed QJL hurts, built improved V3 with MSE-only
   - `back2matching/turboquant` — residual windowing implementation (recent tokens in fp16)

---

## Priority Order If Time Is Limited

If you can only do some phases, prioritize in this order for maximum single-GPU impact:

1. **Phase 1** (Drop QJL) — 30 minutes, free quality win, reduces storage
2. **Phase 4** (Residual window) — 1-2 hours, quality safety net, simple ring buffer
3. **Phase 2** (Outlier detection) — 2-3 hours, major quality improvement
4. **Phase 3** (Adaptive bits) — 2-3 hours, model-specific optimization
5. **Phase 5** (Fused decode) — 4-8 hours, eliminates transient VRAM spike
6. **Phase 6** (Sparse V) — 2-3 hours, decode speedup stacks with Phase 5
7. **Phase 7** (CPU offload) — 4-6 hours, extreme capacity but adds latency