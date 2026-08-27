# 08. Transformer Training, Scaling Laws & Inference Optimization (FSDP, Speculative Decoding, vLLM)

---

## 🌟 Layer 1: The Intuition & Mental Model (ELI5)

### The Deep-Space Rocket & The Supersonic Co-Pilot
1. **Chinchilla Scaling Laws (The Exact Rocket Fuel Ratio)**:
   - For years, people believed building a bigger rocket (e.g. 175 Billion parameters) was the only way to reach higher orbits.
   - DeepMind's Chinchilla paper proved: **A medium rocket with 4x more fuel (tokens) beats a giant rocket running on empty.** For every parameter, you must feed the model at least **20 high-quality tokens**.
2. **PyTorch FSDP / DeepSpeed ZeRO-3 (Disassembling the Giant Engine)**:
   - A 70B model requires 140GB of VRAM just to hold weights, plus 400GB for optimizer states during training. No single GPU can hold it.
   - Instead of duplicating the entire engine on every GPU, **FSDP (Fully Sharded Data Parallel)** saws the engine into 8 pieces. Each GPU holds $\frac{1}{8}\text{th}$ of the weights, gradients, and optimizer states, piecing them together only for the microsecond they are needed in a forward pass.
3. **Speculative Decoding (The Fast Co-Pilot)**:
   - A tiny, ultra-fast 1B draft model guesses the next 5 words in 5 milliseconds.
   - The giant 70B target model checks all 5 words **simultaneously in a single parallel forward pass**. If 4 words are correct, you get 4 tokens in the time of 1, achieving a **$2.5\times$ speedup** at identical mathematical output!

---

## ⚙️ Layer 2: Core Architecture & Under-the-Hood Mechanics

```mermaid
flowchart TD
    subgraph DistributedTrainingEvolution["Distributed Training Memory Sharding (ZeRO / FSDP)"]
        DDP["1. Standard DDP\nReplicates 100% of Weights, Gradients, and Optimizer on every GPU\n(VRAM Limit: 7B models)"]
        ZeRO1["2. ZeRO-Stage 1 / FSDP-OS\nShards Optimizer States (4x VRAM Reduction)"]
        ZeRO2["3. ZeRO-Stage 2 / FSDP-OS+G\nShards Optimizer States + Gradients"]
        ZeRO3["4. ZeRO-Stage 3 / Full FSDP\nShards Parameters + Gradients + Optimizer\n(Train 100B+ models across multi-GPU clusters)"]
        
        DDP --> ZeRO1 --> ZeRO2 --> ZeRO3
    end

    subgraph SpeculativeDecodingMechanics["Speculative Decoding Step Lifecycle"]
        DraftModel["1. Small Draft Model (e.g. LLaMA-3-1B)\nAutoregressively generates K=4 candidate tokens"] --> Candidates["Candidates: ['The', ' market', ' is', ' volatile']"]
        Candidates --> TargetModel["2. Big Target Model (LLaMA-3-70B)\nRuns 1 Single Parallel Forward Pass on all 4 tokens"]
        TargetModel --> Verification["3. Modified Rejection Sampling\nAccepts Token 1, 2, 3 -> Rejects Token 4 & Emits Correction"]
        Verification --> SpeedupResult["Yields 3 Accepted Tokens in 1 Forward Pass (~2.8x Speedup)"]
    end
```

### 1. The Chinchilla Scaling Laws Formulation (Hoffmann et al., 2022)
Total pretraining compute budget $C \approx 6 N D$ FLOPs (where $N$ is parameter count, $D$ is training tokens):
$$\text{Optimal Parameters } N^* \propto C^{0.5}, \quad \text{Optimal Dataset Tokens } D^* \propto C^{0.5}$$
*Key Rule of Thumb*: To train compute-optimally, $D \approx 20 \times N$.
*(e.g., LLaMA-3-8B was trained on 15 Trillion tokens—almost $2,000\times$ its parameter count, making it super-dense and extremely capable during inference).*

### 2. Distributed Training Memory Sharding (FSDP / ZeRO-3)
For a model with $N$ parameters in FP16 (2 bytes):
- **Model Weights**: $2N$ bytes.
- **Gradients**: $2N$ bytes.
- **AdamW Optimizer States**: $12N$ bytes (FP32 master weights $4N$ + momentum $4N$ + variance $4N$).
- **Total per GPU in DDP**: $16N$ bytes ($16\text{ GB per billion parameters}$).
- **Total per GPU in FSDP (over $K$ GPUs)**: $\frac{16N}{K}$ bytes.

---

## 🏢 Layer 3: Real-Time Production Use Case & System Architecture

### Scenario: Production High-Concurrency LLM Inference Cluster with Speculative Decoding & vLLM

```mermaid
sequenceDiagram
    autonumber
    actor Client as Web Application
    participant LB as API Load Balancer
    participant vLLMEngine as vLLM Async Inference Engine
    participant DraftModel as Draft Model: LLaMA-3-1B (GPU 0)
    participant TargetModel as Target Model: LLaMA-3-70B (GPUs 0-3 via TP=4)

    Client->>LB: POST /v1/chat/completions (Stream prompt)
    LB->>vLLMEngine: Enqueue into PagedAttention queue
    loop Speculative Decoding Generation Loop
        vLLMEngine->>DraftModel: Generate K=5 speculative draft tokens
        DraftModel-->>vLLMEngine: Draft: ["Quantum", " mechanics", " explains", " subatomic", " particles"]
        vLLMEngine->>TargetModel: 1 Parallel Forward Pass over 5 draft tokens
        TargetModel-->>vLLMEngine: Verification: Accept 4 tokens, sample new 5th token
        vLLMEngine-->>LB: Emit 4 tokens simultaneously to stream (TTFT: 22ms, TPOT: 3.5ms/token)
    end
    LB-->>Client: Stream completed response at 280 tokens/sec
```

---

## 🛠️ Layer 4: Production Tech Stack & Practical Code

### Production Stack
- **Distributed Training**: `torch.distributed.fsdp` (PyTorch Native), `deepspeed`, `accelerate`.
- **Inference Engines**: `vLLM`, `SGLang`, `TensorRT-LLM`.
- **Quantization**: `bitsandbytes`, `autoawq`.

### Production Example 1: PyTorch Fully Sharded Data Parallel (FSDP) Training Setup

```python
import torch
import torch.nn as nn
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    BackwardPrefetch,
    ShardingStrategy
)
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

def setup_fsdp_model(base_model: nn.Module) -> FSDP:
    """
    Wraps a large PyTorch model with Fully Sharded Data Parallel (FSDP)
    using BF16 mixed precision and full parameter/gradient/optimizer sharding.
    """
    # 1. Configure BF16 Mixed Precision
    bf16_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16
    )

    # 2. Auto-wrap transformer layers with > 50M parameters
    auto_wrap_policy = size_based_auto_wrap_policy(min_num_params=50_000_000)

    # 3. Instantiate FSDP Module
    fsdp_model = FSDP(
        base_model,
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=bf16_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD, # Full ZeRO-3 parameter sharding
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        device_id=torch.cuda.current_device()
    )
    return fsdp_model
```

### Production Example 2: Complete Speculative Decoding Verification Loop in Python

```python
import torch
import torch.nn.functional as F

def speculative_decoding_step(draft_model, target_model, input_ids: torch.Tensor, gamma_lookahead: int = 4):
    """
    Executes one step of Speculative Decoding:
    1. Draft model autoregressively generates gamma tokens.
    2. Target model evaluates all gamma tokens in 1 parallel forward pass.
    3. Rejection sampling accepts/rejects candidate tokens.
    """
    cur_seq = input_ids.clone()
    draft_tokens = []
    
    # 1. Draft phase: generate K=gamma tokens using small model
    for _ in range(gamma_lookahead):
        with torch.no_grad():
            logits = draft_model(cur_seq).logits[:, -1, :]
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
            draft_tokens.append(next_token)
            cur_seq = torch.cat([cur_seq, next_token], dim=-1)
            
    draft_tensor = torch.cat(draft_tokens, dim=-1) # [1, gamma]
    
    # 2. Verification phase: Target model parallel forward pass on (input_ids + draft_tensor)
    with torch.no_grad():
        target_all_logits = target_model(cur_seq).logits # [1, SeqLen + gamma, Vocab]
        
    # Extract logits for draft positions
    start_idx = input_ids.shape[1] - 1
    target_eval_logits = target_all_logits[:, start_idx : start_idx + gamma_lookahead, :]
    target_preds = torch.argmax(target_eval_logits, dim=-1) # [1, gamma]

    # 3. Accept / Reject match checking
    accepted_tokens = []
    for i in range(gamma_lookahead):
        if draft_tensor[0, i] == target_preds[0, i]:
            accepted_tokens.append(draft_tensor[0, i].unsqueeze(0))
        else:
            # Rejection: Emit target model's corrected token and terminate lookahead
            accepted_tokens.append(target_preds[0, i].unsqueeze(0))
            break

    print(f"Speculative Lookahead: {gamma_lookahead} | Accepted Tokens: {len(accepted_tokens)}")
    return torch.cat(accepted_tokens)

# Verification & Test
if __name__ == "__main__":
    print("Speculative Decoding module initialized.")
```

---

## 🚨 Layer 5: Edge Cases, Failure Modes & Staff-Level War Stories

### 1. Speculative Decoding Acceptance Rate Collapse
- **What happens**: When running creative generation with `temperature = 0.9`, the small 1B draft model's probability distribution diverges from the 70B target model. The target model rejects 90% of draft tokens on step 1, causing speculative decoding to run *slower* than standard autoregressive generation due to draft overhead.
- **Production Standard**: Use speculative decoding primarily for **low-temperature / greedy tasks (coding, structured JSON, math, extraction)** where acceptance rate remains $>80\%$.

### 2. The Inter-Node Network All-Gather Bottleneck in FSDP
- **What happens**: Training a 70B model across two separate servers connected via standard 10Gbps Ethernet instead of 400Gbps InfiniBand. GPUs spend 85% of each step waiting on `All-Gather` parameter transfers over the slow network cable, causing GPU compute utilization to crater to 12%.
- **Staff-Level Fix**: Use **Hybrid Sharding (FSDP_HYBRID_SHARD)**: Fully shard parameters across GPUs *within the same physical node* over ultra-fast NVLink (900 GB/s), and use standard Data Parallel replication between distinct nodes.
