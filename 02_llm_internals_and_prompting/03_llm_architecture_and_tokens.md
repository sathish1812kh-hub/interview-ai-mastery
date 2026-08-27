# 03. LLM Architecture, Tokenization & KV-Cache Internals

---

## 🌟 Layer 1: The Intuition & Mental Model (Developer Perspective)

- **The Big Picture**: An autoregressive Large Language Model (LLM) is an ultra-high-throughput probabilistic next-token predictor powering systems like **GitHub Copilot** and **vLLM serving clusters**.
- **The IDE Code Autocomplete Engine (GitHub Copilot)**:
  - When you type `def calculate_fibonacci(n: int) -> int:`, the model takes all preceding tokens and computes a probability distribution over the next token in the vocabulary (`"\n"`, `"    if"`, `"    return"`).
- **Byte-Pair Encoding (Sub-Word Byte Compression)**:
  - Software code contains millions of camelCase and snake_case variable names (`getUserAuthenticationToken`).
  - Instead of maintaining a 10-million-word dictionary, **BPE** breaks symbols into common sub-words: `["get", "User", "Authentication", "Token"]`.
- **KV-Cache (The In-Memory Attention Buffer)**:
  - In a 4,000-token file, generating token 4,001 requires attending to tokens 1–4,000.
  - Without a cache, the engine would re-execute the matrix projection for the previous 4,000 tokens on *every single keystroke* ($O(N^2)$ wasted compute).
  - The **KV-Cache** persists the Key ($K$) and Value ($V$) tensors in GPU VRAM, allowing new tokens to be generated in $O(1)$ constant time per step.
- **Why It Matters**: Directly governs TTFT (Time-to-First-Token), TPOT (Time-per-Output-Token), and GPU VRAM scaling in production LLM microservices.

---

## ⚙️ Layer 2: Deep Theory & Under-the-Hood Mechanics

```mermaid
flowchart TD
    subgraph Token_Pipeline["1. Tokenization & Embedding Lookup"]
        CodeInput["Source Code: 'def parse_json(raw_str):'"] --> BPE["Byte-Pair Encoding (BPE Tokenizer)"]
        BPE --> TokenIDs["Token IDs: [602, 1421, 9821]"]
        TokenIDs --> EmbeddingMatrix["Lookup Embedding Table W_e in R^{V x D} + RoPE"]
    end

    subgraph DecoderStack["2. Autoregressive Decoder Blocks (x N Layers)"]
        EmbeddingMatrix --> PreRMS["RMSNorm"]
        PreRMS --> GQA["Grouped-Query Attention (GQA) + KV-Cache Append"]
        GQA --> ResidualAdd1["Residual Stream (+)"]
        ResidualAdd1 --> PreRMS2["RMSNorm"]
        PreRMS2 --> SwiGLU["SwiGLU Feed-Forward Network"]
        SwiGLU --> ResidualAdd2["Residual Stream (+)"]
    end

    subgraph LogitsPipeline["3. Logit Generation & Sampling Engine"]
        ResidualAdd2 --> FinalNorm["Final RMSNorm"]
        FinalNorm --> LMHead["Linear LM Head: W_u in R^{D x V}"]
        LMHead --> Logits["Logits Vector z in R^V (Vocab Size: 128,256)"]
        Logits --> SoftmaxSampling["Temperature / Top-P / Top-K Softmax Sampling"]
        SoftmaxSampling --> NextToken["Sample Next Token ID -> Emit Token & Cache KV"]
    end
```

### 1. Byte-Pair Encoding (BPE) Tokenization Algorithm
1. **Byte Initialization**: Start with base 256 byte tokens.
2. **Frequency Count**: Count all adjacent token co-occurrences in the training corpus.
3. **Iterative Merge**: Merge the most frequent pair into a single composite token.
4. **Vocabulary Target**: Repeat until vocabulary size reaches target $V$ (e.g. 128,256 in LLaMA-3).

### 2. The Complete LLM Training & Alignment Lifecycle
- **Stage 1: Pre-Training (Next-Token Self-Supervised Learning)**:
  - Compute causal language modeling cross-entropy loss over 15 Trillion tokens:
    $$\mathcal{L}_{\text{CLM}}(\theta) = -\sum_{t=1}^T \log P(x_t \mid x_1, x_2, \dots, x_{t-1}; \theta)$$
- **Stage 2: Supervised Fine-Tuning (SFT / Instruction Tuning)**:
  - Fine-tune on curated `[System, User, Assistant]` structured dialogue datasets to enforce assistant personas.
- **Stage 3: Alignment via DPO (Direct Preference Optimization - Rafailov et al.)**:
  - Directly optimizes policy $\pi_\theta$ against reference model $\pi_{\text{ref}}$ using preferred code/text $y_w$ and rejected $y_l$:
    $$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

### 3. KV-Cache Memory Sizing Formula
- **KV Cache Memory Formula (Bytes)**:
  $$\text{Memory}_{\text{KV}} = 2 \times N_{\text{layers}} \times N_{\text{kv\_heads}} \times d_{\text{head}} \times B_{\text{precision}} \times S_{\text{context}} \times N_{\text{batch}}$$
  - $2$: Two tensors stored ($K$ and $V$).
  - $N_{\text{layers}}$: Number of Transformer layers (32 in LLaMA-3-8B).
  - $N_{\text{kv\_heads}}$: Number of Key/Value heads (8 in GQA).
  - $d_{\text{head}}$: Dimension per head (128).
  - $B_{\text{precision}}$: Bytes per element (2 bytes in FP16/BF16, 1 byte in FP8).
  - $S_{\text{context}}$: Active sequence context length.
  - $N_{\text{batch}}$: Concurrent user batch size.

---

## 🏢 Layer 3: Real-Time Production Use Case & System Architecture

### Scenario: Ultra-Low-Latency Real-Time LLM Token Streaming Service (vLLM Engine)

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Developer in VS Code (GitHub Copilot)
    participant Gateway as FastAPI / Envoy (SSE)
    participant Engine as vLLM Inference Engine (Continuous Batching)
    participant PagedMem as PagedAttention KV-Cache (GPU VRAM)
    participant GPU as NVIDIA H100 Tensor Cores

    Dev->>Gateway: POST /v1/chat/completions (stream=true, prompt="def quicksort(arr):")
    Gateway->>Engine: Enqueue Request into Continuous Batching Scheduler
    Engine->>PagedMem: Allocate Non-Contiguous Virtual Memory Pages
    Engine->>GPU: Run Prefill Forward Pass on Prompt Tokens
    GPU-->>Engine: Generate Token 1: "\n    if"
    Engine-->>Gateway: SSE Chunk: {"content": "\n    if"}
    Gateway-->>Dev: Stream Render "\n    if" in IDE (TTFT: 22ms)
    
    loop Autoregressive Decoding Loop
        Engine->>PagedMem: Fetch & Append KV-Cache for Token t
        Engine->>GPU: Compute single-token forward pass
        GPU-->>Engine: Generate Token t+1: " len(arr) <= 1:"
        Engine-->>Gateway: SSE Chunk: {"content": " len(arr) <= 1:"}
        Gateway-->>Dev: Stream Render in IDE (TPOT: 7.5ms/token)
    end
```

---

## 🛠️ Layer 4: Production Tech Stack & Practical Code

### Production Tech Stack
- **Tokenizers**: `tiktoken` (OpenAI), `tokenizers` (Hugging Face Rust backend).
- **Inference Engines**: `vLLM` (PagedAttention), `SGLang`, `TensorRT-LLM`.
- **Serving & Streaming**: `FastAPI` (Server-Sent Events / SSE), `WebSockets`.

### Production Code: Token Diagnostics & KV-Cache Footprint Calculation in Python

```python
import tiktoken
import torch

def inspect_token_and_kv_cache(prompt: str, model_name: str = "gpt-4o"):
    # 1. Initialize Tiktoken Tokenizer
    enc = tiktoken.encoding_for_model(model_name)
    token_ids = enc.encode(prompt)
    
    print(f"=== Tokenization Report for Model: {model_name} ===")
    print(f"Total Character Count: {len(prompt)}")
    print(f"Total Token Count:     {len(token_ids)}")
    print(f"Tokens/Char Ratio:     {len(token_ids) / len(prompt):.3f}")

    # 2. Compute KV-Cache GPU Memory Formula for an 8B LLaMA-3 GQA Model
    num_layers = 32
    num_kv_heads = 8        # Grouped-Query Attention (GQA)
    head_dim = 128
    precision_bytes = 2     # FP16 (2 bytes)
    seq_len = len(token_ids)
    batch_size = 64         # 64 concurrent developer requests

    kv_cache_bytes_per_seq = 2 * num_layers * num_kv_heads * head_dim * precision_bytes * seq_len
    total_kv_cache_mb = (kv_cache_bytes_per_seq * batch_size) / (1024 * 1024)

    print("\n=== KV-Cache Hardware Footprint (LLaMA-3-8B GQA) ===")
    print(f"KV-Cache per Request: {kv_cache_bytes_per_seq / 1024:.2f} KB")
    print(f"Total VRAM for Batch {batch_size} @ SeqLen {seq_len}: {total_kv_cache_mb:.2f} MB")

# Verification
if __name__ == "__main__":
    sample_code = """
    def parse_api_payload(event: dict) -> dict:
        headers = event.get("headers", {})
        body = json.loads(event.get("body", "{}"))
        return {"status": 200, "user_id": body.get("user_id")}
    """
    inspect_token_and_kv_cache(sample_code)
```

---

## 🚨 Layer 5: Edge Cases, Failure Modes & Staff-Level War Stories

- **Multi-Lingual / Non-English Token Inflation**:
  - *Symptom*: Hindi or Japanese source code comments consume $5\times$ more tokens and cost $5\times$ more API credits than English.
  - *Staff-Level Fix*: Use modern large-vocabulary tokenizers (LLaMA-3 / Qwen-2.5 with 128k+ vocabulary tables) which compress non-English characters into unified tokens.
- **KV-Cache Fragmentation OOM Under Concurrency**:
  - *Symptom*: Serving container crashes with `CUDA Out of Memory` despite only 65% VRAM utilization reported by `nvidia-smi`.
  - *Root Cause*: Naive memory allocation allocates contiguous memory blocks per request; dynamic termination creates unfillable holes.
  - *Staff-Level Fix*: Deploy **PagedAttention (vLLM)** to allocate non-contiguous virtual memory pages in VRAM.
- **Repetition Collapse in Autoregressive Code Generation**:
  - *Symptom*: Model gets stuck generating `return None; return None; return None;`.
  - *Staff-Level Fix*: Apply **Repetition Penalty ($\ge 1.15$)** and **Top-P (Nucleus) Sampling ($p=0.9$)**.
