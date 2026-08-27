# 06. Efficient Attention: FlashAttention-1/2/3, Sliding Window & Ring Attention

---

## 🌟 Layer 1: The Intuition & Mental Model (Developer Perspective)

- **The Big Picture**: Eliminating the GPU memory bandwidth IO bottleneck in Self-Attention by tiling matrix operations directly inside fast on-chip SRAM registers.
- **GPU Hardware Memory IO Hierarchy (HBM vs SRAM)**:
  - **High Bandwidth Memory (HBM3 / Off-Chip VRAM)**: Huge capacity (80GB on H100), but slow bandwidth relative to compute cores ($3.35\text{ TB/s}$).
  - **SRAM (On-Chip L1/Shared Memory)**: Tiny capacity (228KB per SM), but blazing fast bandwidth ($33\text{ TB/s}$ — $10\times$ faster than HBM).
- **Standard Attention (The Memory IO Bottleneck)**:
  - Standard PyTorch computes $S = QK^T$, writes the entire $S \times S$ matrix to slow HBM, reads it back to compute Softmax, writes $P$ back to HBM, and reads $P$ to compute $O = PV$.
  - The GPU spends 95% of its time waiting on memory bus read/write transfers ($O(N^2)$ IO traffic).
- **FlashAttention (Tiled Online Softmax in SRAM)**:
  - Loads small blocks of $Q, K, V$ into on-chip SRAM, computes Online Softmax incrementally, and writes to HBM *only once* at the very end ($O(N)$ IO traffic).
  - Yields **$3\times$ to $5\times$ speedup** and **$10\times$ lower GPU memory footprint**.
- **Why It Matters**: The foundational kernel enabling 128k–1M context windows in modern LLMs.

---

## ⚙️ Layer 2: Deep Theory & Under-the-Hood Mechanics

```mermaid
flowchart TD
    subgraph StandardAttentionIO["Standard Attention Memory IO (Slow)"]
        HBM_In["HBM (VRAM): Q, K, V Matrices"] -->|Read: O(N)| SRAM_1["SRAM: Compute S = QK^T"]
        SRAM_1 -->|Write: O(N^2) Matrix| HBM_S["HBM: Write S Matrix (OOM Risk)"]
        HBM_S -->|Read: O(N^2)| SRAM_2["SRAM: Compute P = Softmax(S)"]
        SRAM_2 -->|Write: O(N^2)| HBM_P["HBM: Write P Matrix"]
        HBM_P -->|Read: O(N^2)| SRAM_3["SRAM: Compute O = P @ V"]
        SRAM_3 -->|Write: O(N)| HBM_Out["HBM: Write Output O"]
    end

    subgraph FlashAttentionIO["FlashAttention IO-Aware Tiling (Fast)"]
        HBM_Fast["HBM (VRAM): Q, K, V"] -->|Stream Small Blocks B_r, B_c| SRAM_Fast["SRAM (On-Chip): Tiled Online Softmax"]
        SRAM_Fast -->|Never write intermediate S or P to HBM!| SRAM_Fast
        SRAM_Fast -->|Single Final Write: O(N)| HBM_Final["HBM: Write Final Output O"]
    end
```

### 1. The Online Softmax Mathematical Breakthrough
Standard Softmax requires two full passes over the entire sequence (Pass 1: find max $m = \max(x)$; Pass 2: compute $\sum e^{x_i - m}$).
**Online Softmax (Milakov & Gimelshein, 2018)** updates softmax incrementally block-by-block without storing intermediate vectors:
Given block 1 with max $m^{(1)}$ and sum $l^{(1)}$, when new block 2 arrives with max $m^{(2)}$ and sum $l^{(2)}$:
$$m^{\text{new}} = \max(m^{(1)}, m^{(2)})$$
$$l^{\text{new}} = e^{m^{(1)} - m^{\text{new}}} l^{(1)} + e^{m^{(2)} - m^{\text{new}}} l^{(2)}$$
$$O^{\text{new}} = \text{diag}\left(e^{m^{(1)} - m^{\text{new}}}\right) O^{(1)} + \left(e^{S^{(2)} - m^{\text{new}}}\right) V^{(2)}$$

### 2. Evolution of FlashAttention Versions
- **FlashAttention-1 (Dao et al., 2022)**: Introduces SRAM Tiling and recomputes intermediate attention matrices on-the-fly during the backward pass instead of caching them in HBM.
- **FlashAttention-2 (Dao, 2023)**: Optimizes parallelization over sequence length across GPU Thread Blocks (Warps), reaching **73% of theoretical peak A100 TFLOPS**.
- **FlashAttention-3 (Dao et al., 2024)**: Exploits NVIDIA Hopper H100 Tensor Memory Accelerators (TMA) and FP8 asynchronous hardware pipelines.

### 3. Long-Context Scaling Techniques
- **Sliding Window Attention (Mistral SWA)**: Each token attends only to the nearest $W = 4096$ tokens ($O(N \cdot W)$ linear compute). Deeper layers achieve full receptive field through stacking.
- **Ring Attention (Liu et al., 2023)**: Distributes a 1M+ token sequence across a physical ring of 8 to 64 GPUs. Each GPU holds a chunk of $Q$, and passes $K, V$ blocks around the ring in a peer-to-peer circle over NVLink.

---

## 🏢 Layer 3: Real-Time Production Use Case & System Architecture

### Scenario: 1-Million-Token Entire Enterprise Repository Code Analysis (Ring Attention)

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Staff Engineer
    participant Gateway as Code Reasoning Gateway
    participant GPU0 as GPU 0 (Chunk 0: 0-250k tokens)
    participant GPU1 as GPU 1 (Chunk 1: 250k-500k tokens)
    participant GPU2 as GPU 2 (Chunk 2: 500k-750k tokens)
    participant GPU3 as GPU 3 (Chunk 3: 750k-1M tokens)

    Dev->>Gateway: Upload entire 1,000,000-token git repo + "Trace vulnerability CVE-2024-912"
    Gateway->>GPU0: Shard prompt across 4 GPUs (250k tokens each)
    
    Note over GPU0,GPU3: Ring Attention Circular Shift Step
    GPU0->>GPU1: Send KV Block 0 via NVLink (900 GB/s)
    GPU1->>GPU2: Send KV Block 1 via NVLink
    GPU2->>GPU3: Send KV Block 2 via NVLink
    GPU3->>GPU0: Send KV Block 3 via NVLink
    
    GPU0->>GPU0: Compute Block Attention with Online Softmax accumulation
    GPU1->>GPU1: Compute Block Attention with Online Softmax accumulation
    
    Gateway-->>Dev: Complete Root-Cause Callgraph across 1M tokens (Latency: 3.8s)
```

---

## 🛠️ Layer 4: Production Tech Stack & Practical Code

### Production Tech Stack
- **Official Kernels**: `flash-attn` (Tri Dao / FlashAttention).
- **Native PyTorch**: `torch.nn.functional.scaled_dot_product_attention` (SDPA).

### Production Code: Benchmarking Native PyTorch FlashAttention-2 Speedup

```python
import torch
import torch.nn.functional as F
import time

def benchmark_attention_efficiency():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("CUDA GPU required to benchmark FlashAttention kernels.")
        return

    batch_size = 4
    num_heads = 32
    head_dim = 128
    seq_lengths = [1024, 4096, 16384, 32768]

    print("=== PyTorch Scaled Dot-Product FlashAttention-2 Benchmark ===")
    print(f"{'Seq Length':<12} | {'VRAM Allocated (MB)':<20} | {'Execution Time (ms)':<20}")
    print("-" * 58)

    for seq_len in seq_lengths:
        q = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=torch.float16)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=torch.float16)
        v = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=torch.float16)

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        
        start_time = time.perf_counter()
        for _ in range(20):
            with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=True):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.cuda.synchronize()
        elapsed_ms = ((time.perf_counter() - start_time) / 20) * 1000
        
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        print(f"{seq_len:<12} | {peak_vram_mb:<20.2f} | {elapsed_ms:<20.2f}")

# Verification
if __name__ == "__main__":
    benchmark_attention_efficiency()
```

---

## 🚨 Layer 5: Edge Cases, Failure Modes & Staff-Level War Stories

- **Head Dimension Hardware Constraints ($d_k \le 256$)**:
  - *Symptom*: Setting `head_dim = 512` causes FlashAttention to silently fail back to standard PyTorch attention, causing instant OOM on 16k context.
  - *Staff-Level Fix*: Always configure `head_dim` as a power of 2 between **64 and 128 (maximum 256)** for GPU SRAM register alignment.
- **Numerical Drift in Online Softmax (FP16 vs BF16)**:
  - *Symptom*: Accumulating online softmax exponential scales over 100,000 tokens in FP16 causes small precision drift and loss spikes.
  - *Staff-Level Fix*: Always use **Bfloat16 (BF16)** which retains the same 8-bit exponent dynamic range as FP32.
