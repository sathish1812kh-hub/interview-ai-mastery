# 01. Transformer Architecture, Scaled Dot-Product & Attention Mechanisms (MHA, MQA, GQA)

---

## 🌟 Layer 1: The Intuition & Mental Model (ELI5)

### The Cocktail Party & The Search Engine Database
Imagine you are at a crowded international party with 500 guests speaking different languages:
1. **The Search Bar Analogy (Queries, Keys, Values)**:
   - **Query ($Q$)**: The question in your mind: *"Who here knows about French wine?"*
   - **Key ($K$)**: The nametags / badges worn by everyone in the room: *"Chef Jean - Sommelier & French Cuisine"*, *"Dr. Bob - Orthopedic Surgeon"*, *"Alice - Software Engineer"*.
   - **Value ($V$)**: The actual knowledge stored inside each person's brain.
2. **Attention Scoring (The Semantic Dot Product)**:
   - You compare your Query ($Q$) against every single person's Key ($K$).
   - Chef Jean's key matches your query with a score of **0.95**. Dr. Bob matches with **0.02**. Alice matches with **0.01**.
   - You multiply each person's Value ($V$) by their match score and sum them up. The resulting synthesized understanding is 95% Chef Jean's knowledge and 2% Dr. Bob's.
3. **MHA vs MQA vs GQA (The Reading Glasses)**:
   - **Multi-Head Attention (MHA - 8 Pairs of Glasses)**: You wear 8 specialized glasses at once (one watches grammar, one watches subject-verb relations, one watches tone). Each head has its own separate $Q, K, V$ projections.
   - **Multi-Query Attention (MQA - 1 Shared Notebook)**: All 8 query heads share a *single* Key and Value head to save memory.
   - **Grouped-Query Attention (GQA - The Modern Gold Standard)**: The middle ground used in **LLaMA 3, Mistral, and Gemma**. 8 query heads share 2 or 4 key/value head groups, balancing top accuracy with 75% smaller KV-Cache footprint.

---

## ⚙️ Layer 2: Core Architecture & Under-the-Hood Mechanics

```mermaid
flowchart TD
    subgraph AttentionMechanisms["Evolution of Attention Architectures"]
        MHA["1. Multi-Head Attention (MHA)\n- H Query Heads\n- H Key Heads\n- H Value Heads\n(Highest VRAM)"]
        GQA["2. Grouped-Query Attention (GQA)\n- H Query Heads\n- G Key Heads (G << H)\n- G Value Heads\n(Optimal Balance - LLaMA 3)"]
        MQA["3. Multi-Query Attention (MQA)\n- H Query Heads\n- 1 Key Head\n- 1 Value Head\n(Lowest VRAM)"]
    end

    subgraph ScaledDotProductMath["Scaled Dot-Product Pipeline"]
        InputX["Input Tensor X [Batch, SeqLen, d_model]"] --> Proj["Linear Projections: W_q, W_k, W_v"]
        Proj --> Q["Q = X @ W_q"]
        Proj --> K["K = X @ W_k"]
        Proj --> V["V = X @ W_v"]
        
        Q & K --> MatMul1["QK^T: Dot Product Similarity"]
        MatMul1 --> Scale["Scale by 1 / sqrt(d_k)"]
        Scale --> Mask["Apply Causal Mask (if Autoregressive)"]
        Mask --> Softmax["Softmax along last axis"]
        Softmax --> AttnWeights["Attention Weights Matrix [SeqLen, SeqLen]"]
        AttnWeights & V --> MatMul2["Weights @ V: Weighted Context Output"]
        MatMul2 --> OutProj["Linear Output Projection: W_o"]
    end
```

### 1. Mathematical Derivations of Scaled Dot-Product Attention
Given matrices $Q, K, V \in \mathbb{R}^{S \times d_k}$:
$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$$
where:
- $\sqrt{d_k}$ is the scaling factor preventing dot products from exploding in large dimensions.
- $M$ is the causal mask ($M_{ij} = -\infty$ for $j > i$) to prevent attending to future tokens.

### 2. Why Divide by $\sqrt{d_k}$?
If components of $q$ and $k$ are independent random variables with mean 0 and variance 1:
$$\mathbb{E}[q \cdot k] = 0, \quad \text{Var}(q \cdot k) = d_k$$
For large $d_k$ (e.g. 128), dot products can have values of $\pm 30$. Passing $\pm 30$ into $\text{Softmax}$ pushes gradients into regions with near-zero slope, causing **vanishing gradients during backpropagation**. Dividing by $\sqrt{d_k}$ pulls variance back to 1.0.

### 3. Cross-Attention vs Self-Attention
- **Self-Attention**: $Q, K, V$ all originate from the *same* sequence ($X_{\text{decoder}}$). Every token attends to other tokens in the same sentence.
- **Cross-Attention**: $Q$ originates from the decoder ($X_{\text{decoder}}$), while $K$ and $V$ originate from the encoder output ($H_{\text{encoder}}$). Enables the decoder to query the source document/audio representation.

---

## 🏢 Layer 3: Real-Time Production Use Case & System Architecture

### Scenario: Real-Time Multilingual Document Translation Engine (Seq2Seq Cross-Attention)

```mermaid
sequenceDiagram
    autonumber
    actor User as Client Application
    participant Gateway as Translation API Gateway
    participant Encoder as Transformer Encoder (Source: German)
    participant CrossAttn as Cross-Attention KV Cache
    participant Decoder as Transformer Decoder (Target: English)

    User->>Gateway: POST /v1/translate {"text": "Die künstliche Intelligenz verändert die Welt."}
    Gateway->>Encoder: Pass German Tokens [S_src=8]
    Encoder->>Encoder: Self-Attention across German Tokens -> Output Hidden States H_enc
    Encoder->>CrossAttn: Precompute & Store K_enc = H_enc @ W_k, V_enc = H_enc @ W_v
    
    Decoder->>CrossAttn: Step 1: Query with <BOS> -> Cross-Attend to K_enc, V_enc
    CrossAttn-->>Decoder: Focus heavily on "künstliche Intelligenz"
    Decoder-->>Gateway: Emit "Artificial"
    
    Decoder->>CrossAttn: Step 2: Query with "Artificial" -> Cross-Attend
    CrossAttn-->>Decoder: Focus on "Intelligenz"
    Decoder-->>Gateway: Emit " Intelligence"
    
    Gateway-->>User: Stream completed translation: "Artificial intelligence is changing the world."
```

---

## 🛠️ Layer 4: Production Tech Stack & Practical Code

### Production Stack
- **Frameworks**: PyTorch 2.x (`torch.nn.functional.scaled_dot_product_attention`), Hugging Face `transformers`.
- **Inference Acceleration**: FlashAttention-2, vLLM, TensorRT-LLM.

### Production Example: Complete Grouped-Query Attention (GQA) Layer in PyTorch

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class GroupedQueryAttention(nn.Module):
    """
    Production-grade Grouped-Query Attention (GQA) as implemented in LLaMA-3 and Mistral.
    num_query_heads (H) is an integer multiple of num_kv_heads (G).
    """
    def __init__(self, d_model: int = 4096, n_query_heads: int = 32, n_kv_heads: int = 8):
        super().__init__()
        assert n_query_heads % n_kv_heads == 0, "Query heads must be a multiple of KV heads"
        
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
        
        # 2. Expand / Repeat K and V to match the number of Query heads
        # Shape: [B, n_kv_heads, S, head_dim] -> [B, n_query_heads, S, head_dim]
        k = k.repeat_interleave(self.num_queries_per_kv, dim=1)
        v = v.repeat_interleave(self.num_queries_per_kv, dim=1)
        
        # 3. Use hardware-accelerated Scaled Dot-Product Attention (FlashAttention backend)
        output = F.scaled_dot_product_attention(
            query=q,
            key=k,
            value=v,
            is_causal=is_causal
        )
        
        # 4. Reshape and project out
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.out_proj(output)

# Verification & Sanity Check
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gqa = GroupedQueryAttention(d_model=512, n_query_heads=8, n_kv_heads=2).to(device)
    
    dummy_x = torch.randn(2, 128, 512, device=device) # Batch=2, SeqLen=128, Dim=512
    out = gqa(dummy_x)
    print(f"GQA Input: {dummy_x.shape} -> GQA Output: {out.shape}")
    assert out.shape == dummy_x.shape, "Shape mismatch in GQA output!"
```

---

## 🚨 Layer 5: Edge Cases, Failure Modes & Staff-Level War Stories

### 1. Softmax Underflow / Numerical Instability
- **What happens**: In unscaled attention, large values ($z > 88$ in FP32 or $z > 11$ in FP16) cause `torch.exp(z)` to overflow to `inf`, producing `NaN` gradients.
- **Production Solution**: Always apply the **Safe Softmax (Log-Sum-Exp trick)**:
  $$\text{Softmax}(z_i) = \frac{\exp(z_i - \max(z))}{\sum_j \exp(z_j - \max(z))}$$

### 2. Multi-Head Attention Memory Scaling Trap in High-Throughput Serving
- **What happens**: Using classic MHA (where $n_{\text{kv}} = n_{\text{query}} = 32$) with 128k context and batch size 64 requires $160\text{ GB}$ of VRAM purely for KV-Cache, leaving zero memory for weights.
- **Staff-Level Fix**: Migrate to **Grouped-Query Attention (GQA with 8 KV heads)**. GQA reduces KV cache size by **75%** while retaining 99.2% of MHA benchmark quality, enabling $4\times$ larger serving concurrency.
