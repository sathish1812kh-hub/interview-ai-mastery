# 03. LLM Architecture, Tokenization & KV-Cache Internals

---

## 🌟 Layer 1: The Intuition & Mental Model (ELI5)

- **The Big Picture**: An LLM is an autoregressive statistical probability machine trained to answer one question: *"Given all preceding text, what is the single most probable next token?"*
- **Tokens (The Lego Syllable Bricks)**:
  - Computers do not read raw words or single letters.
  - **Byte-Pair Encoding (BPE)** breaks text into sub-word chunks: `"unbelievable"` becomes `["un", "believ", "able"]`.
  - 1 token $\approx 0.75$ words in English.
- **KV-Cache (The Note-Taking Scribe)**:
  - When generating word 500, a naive model re-calculates the attention keys and values for words 1–499 from scratch ($O(N^2)$ wasted compute).
  - The **KV-Cache** stores the computed Key ($K$) and Value ($V$) tensors in GPU VRAM, allowing the model to compute only the *single new token* ($O(1)$ per step).
- **Why It Matters**: Controls the throughput, memory footprint, and inference cost of every modern generative AI application.

---

## ⚙️ Layer 2: Deep Theory & Under-the-Hood Mechanics

```mermaid
flowchart TD
    subgraph Token_Lifecycle["1. Tokenization & Embedding"]
        Text["Raw Text: 'Deep learning scales'"] --> BPE["Byte-Pair Encoding (BPE Tokenizer)"]
        BPE --> TokenIDs["Token IDs: [2068, 4129, 9812]"]
        TokenIDs --> EmbeddingMatrix["Lookup Embedding Table W_e in R^{V x D} + RoPE"]
    end

    subgraph TransformerStack["2. Autoregressive Decoder Blocks (x N Layers)"]
        EmbeddingMatrix --> PreRMS["RMSNorm"]
        PreRMS --> GQA["Grouped-Query Attention (GQA) + KV-Cache Append"]
        GQA --> ResidualAdd1["Residual Stream (+)"]
        ResidualAdd1 --> PreRMS2["RMSNorm"]
        PreRMS2 --> SwiGLU["SwiGLU Feed-Forward Network"]
        SwiGLU --> ResidualAdd2["Residual Stream (+)"]
    end

    subgraph LogitsGeneration["3. Sampling & Logit Dequantization"]
        ResidualAdd2 --> FinalNorm["Final RMSNorm"]
        FinalNorm --> LMHead["Linear LM Head: W_u in R^{D x V}"]
        LMHead --> Logits["Logits Vector z in R^V (Vocab Size: 128,256)"]
        Logits --> SoftmaxSampling["Temperature / Top-P / Top-K Softmax Sampling"]
        SoftmaxSampling --> NextToken["Sample Next Token ID -> Emit & Cache"]
    end
```

### 1. Byte-Pair Encoding (BPE) Tokenization Algorithm
1. **Initialization**: Start with a base vocabulary of individual characters/bytes (256 ASCII bytes).
2. **Frequency Count**: Count all adjacent token pairs in the entire training corpus.
3. **Iterative Merge**: Merge the single most frequent pair into a new token.
4. **Repeat**: Continue merging until vocabulary size reaches target $V$ (e.g. 128,256 in LLaMA-3, 100k in GPT-4o).

### 2. The Complete LLM Training & Alignment Lifecycle
- **Stage 1: Self-Supervised Pre-Training (Next-Token Prediction)**:
  - Dataset: 3 to 15 Trillion tokens of raw web, code, and book text.
  - Loss Function: Causal Language Modeling Loss
    $$\mathcal{L}_{\text{CLM}}(\theta) = -\sum_{t=1}^T \log P(x_t \mid x_1, x_2, \dots, x_{t-1}; \theta)$$
- **Stage 2: Supervised Fine-Tuning (SFT / Instruction Tuning)**:
  - Dataset: Curated `[System, User, Assistant]` conversational pairs.
  - Objective: Teaches the model to follow instructions and act as an assistant rather than raw auto-completer.
- **Stage 3: Alignment via DPO (Direct Preference Optimization - Rafailov et al.)**:
  - Eliminates the need for a separate Reinforcement Learning reward model.
  - Optimizes policy directly using preferred response $y_w$ and dispreferred response $y_l$:
    $$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

### 3. KV-Cache Mathematical Sizing Formula
- **KV Cache Memory Formula (Bytes)**:
  $$\text{Memory}_{\text{KV}} = 2 \times N_{\text{layers}} \times N_{\text{kv\_heads}} \times d_{\text{head}} \times B_{\text{precision}} \times S_{\text{context}} \times N_{\text{batch}}$$
  - $2$: Two tensors stored ($K$ and $V$).
  - $N_{\text{layers}}$: Number of Transformer layers (e.g., 32 in LLaMA-3-8B).
  - $N_{\text{kv\_heads}}$: Number of Key/Value heads (e.g., 8 in GQA).
  - $d_{\text{head}}$: Dimension per head (e.g., 128).
  - $B_{\text{precision}}$: Bytes per element (2 bytes for FP16/BF16, 1 byte for FP8).
  - $S_{\text{context}}$: Sequence context length.
  - $N_{\text{batch}}$: Concurrent user batch size.

---

## 🏢 Layer 3: Real-Time Production Use Case & System Architecture

### Scenario: Ultra-Low-Latency Real-Time LLM Token Streaming Service (vLLM Engine)

```mermaid
sequenceDiagram
    autonumber
    actor Client as Browser Client
    participant API as FastAPI / Envoy Gateway (SSE)
    participant vLLM as vLLM PagedAttention Scheduler
    participant VRAM as GPU KV-Cache Memory Pages
    participant TensorCore as NVIDIA H100 Tensor Cores

    Client->>API: POST /v1/chat/completions (stream=true, prompt="Explain PagedAttention")
    API->>vLLM: Enqueue Request into Continuous Batching Queue
    vLLM->>VRAM: Allocate Non-Contiguous Virtual Memory Pages
    vLLM->>TensorCore: Execute Prefill Forward Pass on Prompt Tokens
    TensorCore-->>vLLM: Emit Token 1: "Paged"
    vLLM-->>API: SSE Chunk: {"content": "Paged"}
    API-->>Client: Render Token 1 (Time-to-First-Token: 24ms)
    
    loop Autoregressive Token Decoding Loop
        vLLM->>VRAM: Fetch & Append Cached KV Blocks
        vLLM->>TensorCore: Single-token Forward Pass
        TensorCore-->>vLLM: Emit Token t+1: "Attention"
        vLLM-->>API: SSE Chunk: {"content": "Attention"}
        API-->>Client: Render Token t+1 (Time-Per-Output-Token: 7.8ms)
    end
```

---

## 🛠️ Layer 4: Production Tech Stack & Practical Code

### Production Tech Stack
- **Tokenizers**: `tiktoken` (OpenAI), `tokenizers` (Hugging Face Rust backend).
- **Inference Engines**: `vLLM` (PagedAttention), `SGLang`, `TensorRT-LLM`.
- **Serving Interfaces**: `FastAPI` (Server-Sent Events / SSE), `WebSockets`.

### Production Code: Token Diagnostics & KV-Cache Sizing Calculator in Python

```python
import tiktoken
import torch

def diagnose_tokenization_and_kv_footprint(prompt: str, model_name: str = "gpt-4o"):
    # 1. Tokenize using Tiktoken
    enc = tiktoken.encoding_for_model(model_name)
    token_ids = enc.encode(prompt)
    
    print(f"=== Tokenization Report for [{model_name}] ===")
    print(f"Character Count: {len(prompt)}")
    print(f"Token Count:     {len(token_ids)}")
    print(f"Char/Token Ratio: {len(prompt)/len(token_ids):.2f}")

    # 2. KV-Cache Sizing for LLaMA-3-8B (GQA: 32 layers, 8 KV heads, 128 dim)
    num_layers = 32
    num_kv_heads = 8
    head_dim = 128
    precision_bytes = 2 # FP16
    seq_len = len(token_ids)
    batch_size = 64     # 64 concurrent requests

    bytes_per_seq = 2 * num_layers * num_kv_heads * head_dim * precision_bytes * seq_len
    total_mb = (bytes_per_seq * batch_size) / (1024 * 1024)

    print("\n=== KV-Cache Hardware Sizing (LLaMA-3-8B GQA) ===")
    print(f"KV-Cache per Request: {bytes_per_seq / 1024:.2f} KB")
    print(f"Total VRAM for Batch 64 @ SeqLen {seq_len}: {total_mb:.2f} MB")

# Verification
if __name__ == "__main__":
    sample = "Agentic AI orchestration enables autonomous multi-model systems to plan and execute tasks."
    diagnose_tokenization_and_kv_footprint(sample)
```

---

## 🚨 Layer 5: Edge Cases, Failure Modes & Staff-Level War Stories

- **Multi-Lingual Token Tax (Non-English Inflation)**:
  - *Symptom*: A Japanese or Hindi prompt costs $5\times$ more API credits and hits context limits $5\times$ faster than the English translation.
  - *Root Cause*: Legacy tokenizers (like GPT-2/3) had small vocabularies ($50\text{k}$) where non-ASCII characters were split into individual bytes.
  - *Staff-Level Fix*: Use modern large-vocabulary tokenizers (LLaMA-3 / Qwen-2.5 with $128\text{k} - 152\text{k}$ vocabularies) which compress non-English text into single tokens.
- **KV-Cache Memory Fragmentation & OOM Crashing**:
  - *Symptom*: GPU crashes with `CUDA Out of Memory` despite only 65% memory utilization reported.
  - *Root Cause*: Traditional PyTorch allocates contiguous memory chunks per sequence. When requests finish dynamically, memory becomes riddled with unusable small holes (virtual memory fragmentation).
  - *Staff-Level Fix*: Deploy **PagedAttention (vLLM)** which stores KV-cache in non-contiguous virtual memory blocks like an OS paging system.
- **Degenerative Repetition Collapse**:
  - *Symptom*: The model gets stuck in an infinite loop repeating `"and the same and the same and the same"`.
  - *Root Cause*: Deterministic greedy sampling with high logit feedback loops.
  - *Staff-Level Fix*: Enforce **Repetition Penalty ($\ge 1.1$)**, **Top-P (Nucleus) Sampling ($p=0.9$)**, and **Frequency Penalties**.
