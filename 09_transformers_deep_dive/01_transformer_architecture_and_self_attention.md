# 01. Transformer Architecture, Scaled Dot-Product & Attention Mechanisms (MHA, MQA, GQA)

---

## 🌟 Layer 1: The Intuition & Mental Model (Developer Perspective)

- **The Big Picture**: Self-Attention replaces sequential loop iterations with a parallelized, differentiable **In-Memory Soft Key-Value Hashmap lookup**.
- **The Differentiable Key-Value Store Analogy**:
  - **Query ($Q$)**: The search query vector representing the current token's information need (e.g. `lookup_variable_declaration("user_id")`).
  - **Key ($K$)**: The index tags / headers of all available tokens in the sequence buffer.
  - **Value ($V$)**: The actual payload representations stored at each token location.
  - **Attention Weights ($QK^T / \sqrt{d_k}$)**: The continuous similarity match score (Softmax) between the Query and all Keys.
  - **Output Context**: A weighted linear combination of all Values: $\sum \text{Score}_i \cdot V_i$.
- **MHA vs MQA vs GQA (KV-Cache Memory Optimization)**:
  - **Multi-Head Attention (MHA)**: 32 Query heads, 32 Key heads, 32 Value heads. Highest VRAM footprint.
  - **Multi-Query Attention (MQA)**: 32 Query heads share a *single* Key and Value head. Lowest VRAM, slight degradation on complex reasoning.
  - **Grouped-Query Attention (GQA - LLaMA 3 / Mistral Standard)**: 32 Query heads grouped into 8 KV head pairs. **75% smaller KV-Cache VRAM** with zero quality loss.
- **Why It Matters**: Forms the core computational engine of all modern LLMs and determines GPU serving throughput.

---

## ⚙️ Layer 2: Deep Theory & Under-the-Hood Mechanics

```mermaid
flowchart TD
    subgraph AttentionArchitectures["Evolution of Attention Mechanisms"]
        MHA["1. Multi-Head Attention (MHA)\n- H Query, H Key, H Value Heads\n(High KV VRAM)"]
        GQA["2. Grouped-Query Attention (GQA)\n- H Query Heads grouped over G KV Heads\n(LLaMA-3 / Mistral Standard)"]
        MQA["3. Multi-Query Attention (MQA)\n- H Query Heads, 1 Key, 1 Value Head\n(Lowest KV VRAM)"]
    end

    subgraph ScaledDotProductPipeline["Scaled Dot-Product Attention Pipeline"]
        InputX["Input Tensor X in R^{B x S x D}"] --> LinearProjs["Linear Projections: W_q, W_k, W_v"]
        LinearProjs --> Q["Q = X @ W_q"]
        LinearProjs --> K["K = X @ W_k"]
        LinearProjs --> V["V = X @ W_v"]
        
        Q & K --> MatMul1["QK^T: Dot-Product Token Cross-Correlation"]
        MatMul1 --> Scale["Scale by 1 / sqrt(d_k)"]
        Scale --> Mask["Apply Causal Mask M (M_ij = -inf for j > i)"]
        Mask --> Softmax["Softmax along last dimension"]
        Softmax --> AttnWeights["Attention Matrix A in R^{S x S}"]
        AttnWeights & V --> MatMul2["Output = A @ V"]
        MatMul2 --> OutProj["Linear Output Projection: W_o"]
    end
```

### 1. Mathematical Derivations of Scaled Dot-Product Attention
Given matrices $Q, K, V \in \mathbb{R}^{S \times d_k}$:
$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$$
where:
- $\sqrt{d_k}$ is the scaling factor preventing dot products from exploding into regions of vanishing gradients.
- $M$ is the causal lower-triangular mask ($M_{ij} = -\infty$ for $j > i$) preventing attending to future tokens.

### 2. Why Divide by $\sqrt{d_k}$?
If components of $q$ and $k$ are independent random variables with mean 0 and variance 1:
$$\mathbb{E}[q \cdot k] = 0, \quad \text{Var}(q \cdot k) = d_k$$
For large $d_k$ (e.g. 128), dot products can have values of $\pm 30$. Passing $\pm 30$ into $\text{Softmax}$ pushes gradients into regions with near-zero slope ($\sigma'(z) \approx 0$). Dividing by $\sqrt{d_k}$ normalizes the variance back to 1.0.

### 3. Cross-Attention vs Self-Attention
- **Self-Attention**: $Q, K, V$ all originate from the *same* sequence ($X_{\text{decoder}}$).
- **Cross-Attention**: $Q$ originates from the decoder ($X_{\text{decoder}}$), while $K$ and $V$ originate from the encoder output ($H_{\text{encoder}}$). Enables the decoder to query source audio/document representations.

---

## 🏢 Layer 3: Real-Time Production Use Case & System Architecture

### Scenario: Real-Time Machine Translation API with Seq2Seq Cross-Attention (<50ms SLA)

```mermaid
sequenceDiagram
    autonumber
    actor Client as API Client
    participant Gateway as Translation Gateway
    participant Encoder as Transformer Encoder (Source: German)
    participant CrossKV as Cross-Attention KV Cache
    participant Decoder as Transformer Decoder (Target: English)

    Client->>Gateway: POST /v1/translate {"text": "Die künstliche Intelligenz verändert die Welt."}
    Gateway->>Encoder: Ingest Source German Tokens [S=8]
    Encoder->>Encoder: Self-Attention across German Tokens -> Hidden States H_enc
    Encoder->>CrossKV: Precompute & Store K_enc = H_enc @ W_k, V_enc = H_enc @ W_v
    
    Decoder->>CrossKV: Step 1: Query with <BOS> -> Cross-Attend to K_enc, V_enc
    CrossKV-->>Decoder: Attend to "künstliche Intelligenz"
    Decoder-->>Gateway: Emit Token 1: "Artificial"
    
    Decoder->>CrossKV: Step 2: Query with "Artificial" -> Cross-Attend
    CrossKV-->>Decoder: Attend to "Intelligenz"
    Decoder-->>Gateway: Emit Token 2: " Intelligence"
    
    Gateway-->>Client: Stream completed translation: "Artificial intelligence is changing the world."
```

---

## 🛠️ Layer 4: Production Tech Stack & Practical Code

### Production Tech Stack
- **Frameworks**: `PyTorch 2.x` (`torch.nn.functional.scaled_dot_product_attention`), `transformers`.
- **Inference Engines**: `vLLM`, `TensorRT-LLM`, `SGLang`.

### Production Code: Grouped-Query Attention (GQA) Implementation in PyTorch

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GroupedQueryAttention(nn.Module):
    """
    Production Grouped-Query Attention (GQA) layer as implemented in LLaMA-3 and Mistral.
    num_query_heads (H) is an integer multiple of num_kv_heads (G).
    """
    def __init__(self, d_model: int = 4096, n_query_heads: int = 32, n_kv_heads: int = 8):
        super().__init__()
        assert n_query_heads % n_kv_heads == 0, "Query heads must be divisible by KV heads"
        
        self.d_model = d_model
        self.n_query_heads = n_query_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_query_heads
        self.num_queries_per_kv = n_query_heads // n_kv_heads # e.g. 32 // 8 = 4
        
        # Projections
        self.q_proj = nn.Linear(d_model, n_query_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        
        # 1. Project Q, K, V
        q = self.q_proj(x).view(batch_size, seq_len, self.n_query_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        
        # 2. Expand K and V across grouped query heads
        k = k.repeat_interleave(self.num_queries_per_kv, dim=1)
        v = v.repeat_interleave(self.num_queries_per_kv, dim=1)
        
        # 3. Hardware-Accelerated Scaled Dot-Product Attention
        output = F.scaled_dot_product_attention(query=q, key=k, value=v, is_causal=is_causal)
        
        # 4. Reshape and project out
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.out_proj(output)

# Verification
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gqa = GroupedQueryAttention(d_model=512, n_query_heads=8, n_kv_heads=2).to(device)
    dummy_input = torch.randn(2, 128, 512, device=device)
    out = gqa(dummy_input)
    print(f"GQA Output Shape: {out.shape}")
```

---

## 🚨 Layer 5: Edge Cases, Failure Modes & Staff-Level War Stories

- **Softmax Underflow & Numerical Instability**:
  - *Symptom*: In unscaled attention, large values ($z > 88$ in FP32) cause `torch.exp(z)` to overflow to `inf`, generating `NaN` gradients.
  - *Staff-Level Fix*: Apply the **Log-Sum-Exp Trick**: $\text{Softmax}(z_i) = \frac{\exp(z_i - \max(z))}{\sum_j \exp(z_j - \max(z))}$.
- **Multi-Head Attention VRAM Explosion in Serving**:
  - *Symptom*: Classic MHA with 128k context and batch size 64 requires $160\text{ GB}$ of VRAM purely for KV-Cache.
  - *Staff-Level Fix*: Migrate to **Grouped-Query Attention (GQA with 8 KV heads)**, reducing KV cache size by **75%** while retaining 99.2% of MHA benchmark accuracy.
