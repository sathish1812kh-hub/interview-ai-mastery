# 14. AI GPU Compatibility, Infrastructure & Hardware Profiling

---

## 🌟 Layer 1: The Intuition & Mental Model (ELI5)

- **The Big Picture**: Mastering the physical GPU hardware, memory bandwidth limits, and quantization formats required to run billion-parameter AI models at peak performance without running out of memory.
- **The Formula 1 Pit Crew & Engine Dyno**:
  - **GPU VRAM (The Fuel Tank)**: If your model requires 40 liters of fuel (40GB VRAM) and your GPU only has 24 liters, the car cannot start (**CUDA Out of Memory crash**).
  - **Quantization (Fuel Compression / Freeze-Drying)**:
    - FP32 = 4 bytes per number.
    - FP16/BF16 = 2 bytes per number.
    - **INT4 (AWQ/GGUF)** = 0.5 byte per number (shrinking a 70GB model down to 18GB so it fits into a consumer 24GB RTX 4090).
  - **Memory Bandwidth vs Compute (The Fuel Pump vs Engine RPM)**:
    - First token generation is **Compute-Bound** (massive matrix multiplication using Tensor Cores).
    - Subsequent token generation is **Memory-Bound** (waiting on memory bandwidth to move weights from VRAM to compute cores).
  - **Hardware Profilers (`nvidia-smi` / PyTorch Profiler)**: The telemetry dashboard showing temperatures, memory leaks, and GPU utilization bottlenecks.
- **Why It Matters**: Prevents costly cloud infrastructure over-provisioning and CUDA OOM crashes.

---

## ⚙️ Layer 2: Deep Theory & Under-the-Hood Mechanics

```mermaid
flowchart TD
    subgraph GPU_Silicon["NVIDIA GPU Silicon Architecture (H100 / A100)"]
        HBM["High Bandwidth Memory (HBM3: 3.35 TB/s Bandwidth)"]
        L2["Shared L2 Cache (50 MB)"]
        SM["Streaming Multiprocessors (132 SMs)"]
        SRAM["Shared Memory / Register Files (228 KB per SM)"]
        TensorCores["4th Gen Tensor Cores (FP8 / FP16 / BF16 / INT8)"]
        
        HBM <-->|NVLink: 900 GB/s / PCIe Gen5| L2
        L2 <--> SM
        SM --> SRAM
        SM --> TensorCores
    end

    subgraph VRAM_Formula["Total VRAM Sizing Equation"]
        TotalVRAM["Total Required VRAM"]
        Weights["1. Model Weights: P * (Bits / 8) * 1.15 bytes"]
        KVCache["2. KV-Cache: 2 * L * H * D * Prec * S * Batch"]
        Acts["3. Activations: Batch * SeqLen * HiddenDim"]
        CUDA["4. CUDA Runtime Overhead (~1.5 - 2.0 GB)"]
        
        TotalVRAM --> Weights
        TotalVRAM --> KVCache
        TotalVRAM --> Acts
        TotalVRAM --> CUDA
    end
```

### 1. VRAM Sizing Mathematical Equations
For a model with $P$ billion parameters, precision $B$ bytes per parameter:
$$\text{Weight VRAM (GB)} = P \times B \times 1.15 \quad (\text{including 15\% buffer margin})$$
- **Llama-3-70B in FP16 (2 bytes)**: $70 \times 2 = 140\text{ GB}$ (Requires 2x A100 80GB GPUs).
- **Llama-3-70B in AWQ INT4 (0.5 byte)**: $70 \times 0.5 = 35\text{ GB}$ (Fits on 1x A100 40GB or 2x RTX 4090 24GB GPUs).

### 2. Modern Quantization Formats Comparison
| Quantization Method | **Target Hardware** | **Format** | **Perplexity Loss** | **Inference Engine** |
| :--- | :--- | :--- | :--- | :--- |
| **AWQ (Activation-aware)** | NVIDIA GPUs (Data Center) | 4-bit INT | Near Zero ($<0.4\%$) | vLLM, TensorRT-LLM, TGI |
| **GPTQ** | NVIDIA GPUs | 4-bit INT | Very Low ($<0.8\%$) | AutoGPTQ, vLLM, ExLlamaV2 |
| **GGUF** | Apple Silicon / CPU / Edge | 2-bit to 8-bit | Low to Moderate | llama.cpp, Ollama |
| **FP8 (E4M3 / E5M2)** | Hopper H100 / Blackwell B200| 8-bit Float | Identical to FP16 | vLLM, TensorRT-LLM |

### 3. Distributed Parallelism Taxonomy
- **Tensor Parallelism (TP)**:
  - Shards individual weight matrices ($W_q, W_k, W_v, W_{\text{mlp}}$) across GPUs within the **same node** over ultra-fast **NVLink** (e.g. `tp_size=4` on 4x H100).
- **Pipeline Parallelism (PP)**:
  - Distributes Transformer layers sequentially across multiple nodes (Layers 1–20 on Node 1, Layers 21–40 on Node 2).
- **Data Parallelism (DP)**:
  - Replicates model weights across distinct workers to serve independent concurrent batches.

---

## 🏢 Layer 3: Real-Time Production Use Case & System Architecture

### Scenario: Enterprise Self-Hosted Llama-3-70B Cluster on 4x NVIDIA A100 GPUs (TP=4)

```mermaid
sequenceDiagram
    autonumber
    actor Microservice as Backend Microservice
    participant LB as Traefik Load Balancer
    participant vLLM as vLLM Serving Engine (Continuous Batching)
    participant GPU0 as GPU 0 (TP Rank 0)
    participant GPU1 as GPU 1 (TP Rank 1)
    participant NVLink as NVLink Interconnect (600 GB/s)

    Microservice->>LB: POST /v1/chat/completions (Batch of 64 concurrent requests)
    LB->>vLLM: Enqueue into PagedAttention scheduler
    vLLM->>GPU0: Broadcast Token Tensors
    vLLM->>GPU1: Broadcast Token Tensors
    GPU0->>NVLink: All-Reduce Matrix Multiplication
    GPU1->>NVLink: All-Reduce Matrix Multiplication
    NVLink-->>vLLM: Fused Next-Token Logits
    vLLM-->>LB: Stream 64 parallel token streams (Throughput: 1,920 tokens/sec)
    LB-->>Microservice: Stream to client applications
```

---

## 🛠️ Layer 4: Production Tech Stack & Practical Code

### Production Tech Stack
- **Profiling & Diagnostics**: `nvidia-smi`, `PyTorch Profiler`, `Nsight Systems`, `nvtop`.
- **Serving Engines**: `vLLM`, `TensorRT-LLM`, `TGI`.
- **Quantization Tools**: `autoawq`, `bitsandbytes`.

### Production Diagnostic Commands & Profiling Script

```bash
# 1. Real-time GPU telemetry: VRAM used, GPU utilization, temperature, power draw
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.free,temperature.gpu,power.draw --format=csv -l 1

# 2. Launch production vLLM instance with Tensor Parallelism & AWQ Quantization
python3 -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Meta-Llama-3-70B-Instruct \
    --quantization awq \
    --tensor-parallel-size 4 \
    --gpu-memory-utilization 0.92 \
    --max-model-len 8192 \
    --port 8000
```

### Production Code: Hardware Sizing & Memory Calculator in Python

```python
def calculate_hardware_sizing(
    param_count_billions: float,
    context_length: int,
    batch_size: int,
    quant_bits: int = 16,
    num_layers: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128
):
    # 1. Weights Memory
    bytes_per_param = quant_bits / 8.0
    weights_gb = (param_count_billions * 1e9 * bytes_per_param) / (1024**3)

    # 2. KV-Cache Memory (2 * layers * kv_heads * head_dim * 2 bytes * seq_len * batch)
    kv_bytes = 2 * num_layers * num_kv_heads * head_dim * 2 * context_length * batch_size
    kv_gb = kv_bytes / (1024**3)

    # 3. CUDA Runtime & Activation Overhead (~15%)
    overhead_gb = (weights_gb + kv_gb) * 0.15 + 1.5
    total_gb = weights_gb + kv_gb + overhead_gb

    print(f"=== Sizing for {param_count_billions}B Model ({quant_bits}-bit) ===")
    print(f"Model Weights:  {weights_gb:.2f} GB")
    print(f"KV-Cache:       {kv_gb:.2f} GB (Batch {batch_size}, Ctx {context_length})")
    print(f"CUDA Overhead:  {overhead_gb:.2f} GB")
    print(f"TOTAL VRAM:     {total_gb:.2f} GB")
    
    if total_gb <= 24:
        print("Hardware Recommendation: 1x RTX 4090 (24GB)")
    elif total_gb <= 80:
        print("Hardware Recommendation: 1x NVIDIA A100/H100 (80GB)")
    else:
        num_gpus = int(total_gb // 80) + 1
        print(f"Hardware Recommendation: {num_gpus}x NVIDIA A100/H100 (80GB) with Tensor Parallelism={num_gpus}")

# Verification
if __name__ == "__main__":
    calculate_hardware_sizing(param_count_billions=70, context_length=8192, batch_size=32, quant_bits=4, num_layers=80)
```

---

## 🚨 Layer 5: Edge Cases, Failure Modes & Staff-Level War Stories

- **CUDA Memory Virtual Fragmentation (The Phantom OOM)**:
  - *Symptom*: PyTorch throws `torch.cuda.OutOfMemoryError: Tried to allocate 256MB. GPU has 6.5GB free total, but only 128MB contiguous block.`
  - *Staff-Level Fix*: Set `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` or deploy **vLLM PagedAttention** which uses non-contiguous virtual memory paging.
- **Compute-Bound vs Memory-Bound Bottleneck (The Roofline Model Trap)**:
  - *Symptom*: Adding more Tensor Cores fails to speed up single-user text generation.
  - *Root Cause*: In single-user autoregressive decoding, arithmetic intensity is $<1 \text{ FLOP/byte}$. The GPU spends 95% of its time idling, waiting on memory bandwidth.
  - *Staff-Level Fix*: Increase concurrency via **Continuous Batching** or deploy **Speculative Decoding** to convert memory-bound steps into compute-bound batch checks.
- **Quantization Perplexity Degradation in Outlier Channels**:
  - *Symptom*: 4-bit naive INT4 model outputs gibberish.
  - *Staff-Level Fix*: Use **AWQ (Activation-aware Weight Quantization)** which preserves the top 1% salient activation outlier channels in FP16 precision.
