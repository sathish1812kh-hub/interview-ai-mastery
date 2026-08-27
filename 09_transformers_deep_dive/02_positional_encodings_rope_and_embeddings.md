# 02. Positional Encodings, RoPE (Rotary Position Embeddings) & Context Scaling

---

## 🌟 Layer 1: The Intuition & Mental Model (Developer Perspective)

- **The Big Picture**: Unlike sequential RNNs, Transformer Self-Attention is mathematically permutation-invariant—without positional encodings, `"user_id = auth_id"` and `"auth_id = user_id"` look identical.
- **Absolute Embeddings vs Relative Rotations (RoPE)**:
  - **Absolute Positional Embeddings (BERT / GPT-2)**: Hardcoded 1D coordinate vectors added directly to token embeddings ($E_{\text{token}} + E_{\text{pos}}$). If trained on 2,048 tokens, querying token 2,049 throws index out-of-bounds errors.
  - **RoPE - Rotary Position Embeddings (Su et al., 2021 - LLaMA 3 / Qwen)**:
    - Treats embedding channels as 2D coordinate pairs on a complex number plane.
    - Token at index $m$ is rotated by angle $m\theta$; token at index $n$ is rotated by $n\theta$.
    - When computing $Q K^T$, the dot product depends **strictly on the relative offset $(m - n)$**, allowing seamless context extrapolation from 8k to 128k tokens.
- **Why It Matters**: Enables modern 128k–1M token context windows in LLaMA 3, Mistral, and DeepSeek.

---

## ⚙️ Layer 2: Deep Theory & Under-the-Hood Mechanics

```mermaid
flowchart TD
    subgraph PositionalEvolution["Positional Encoding Family Tree"]
        Sinusoidal["1. Sinusoidal Absolute (Vaswani 2017)\nsin/cos fixed frequency functions"] --> Learned["2. Learned 1D Embeddings (BERT, GPT-2)\nLookup Table W_pos"]
        Learned --> Relative["3. Relative Positional (T5, Transformer-XL)\nBias matrix added to Attention logits"]
        Relative --> ALiBi["4. ALiBi (Press et al. 2021)\nLinear distance penalty slope on QK^T"]
        Relative --> RoPE["5. RoPE: Rotary Positional Embedding (Su et al. 2021)\n2D Complex Plane Vector Rotations (LLaMA 3, Qwen)"]
        RoPE --> YaRN["6. YaRN & NTK-Aware Scaling\nFrequency interpolation for 128k+ long context"]
    end

    subgraph RoPEMechanics["Rotary Positional Embedding Mechanics"]
        InputVector["2D Sub-vector: (x1, x2) at position m"] --> RotationMatrix["Multiply by Rotation Matrix R_theta,m:\n[cos(m*theta), -sin(m*theta)]\n[sin(m*theta),  cos(m*theta)]"]
        RotationMatrix --> RotatedVector["Rotated Vector (x1', x2')"]
        RotatedVector --> InvariantDotProduct["Dot Product <R_m q, R_n k> = g(q, k, m-n)"]
    end
```

### 1. Mathematical Formulation of RoPE
For a vector $\mathbf{x} = (x_1, x_2, \dots, x_d)^T$, group elements into $d/2$ pairs: $(x_{2i-1}, x_{2i})$.
Each pair is rotated by angle $m \theta_i$ where $\theta_i = \text{base}^{-2(i-1)/d}$:
$$R_{\Theta, m}^d = \text{diag}\left( R_{\theta_1, m}, R_{\theta_2, m}, \dots, R_{\theta_{d/2}, m} \right)$$
$$R_{\theta_i, m} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix}$$
When computing attention:
$$\langle R_{\Theta, m}^d \mathbf{q}, R_{\Theta, n}^d \mathbf{k} \rangle = \mathbf{q}^T (R_{\Theta, m}^d)^T R_{\Theta, n}^d \mathbf{k} = \mathbf{q}^T R_{\Theta, n-m}^d \mathbf{k}$$
The attention score is strictly a function of the relative distance $(n - m)$.

### 2. Long-Context Scaling: Linear RoPE vs NTK-Aware vs YaRN
When extending context from $L = 8\text{k}$ to $L' = 128\text{k}$ (scale factor $s = 16$):
- **Linear RoPE Interpolation**: Scales positions $m \to m / s$. Compresses all frequencies equally, blurring high-frequency local relationships.
- **NTK-Aware Scaling**: Scales high frequencies less and low frequencies more, preserving local grammar while extending global horizon.
- **YaRN (Yet another RoPE extensioN)**: Applies temperature correction to attention logits to prevent entropy collapse across 128k+ tokens.

---

## 🏢 Layer 3: Real-Time Production Use Case & System Architecture

### Scenario: 128k-Token Monorepo Architecture Audit Engine (Base $\theta = 500,000$)

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Systems Architect
    participant App as Monorepo Analyzer API
    participant RoPE as RoPE Frequency Scaling (theta=500k)
    participant Model as LLaMA-3-8B-Instruct (128k Context)

    Dev->>App: Upload 120-File Git Repo (115,000 Tokens) + "Trace circular dependency in AuthModule"
    App->>App: Tokenize 115k Tokens into Input Tensors
    App->>RoPE: Compute Complex Rotary Frequencies (Base theta=500,000)
    RoPE->>Model: Inject RoPE Rotated Q and K Tensors
    Model->>Model: Execute Self-Attention across 115k Context with Relative Ring Invariance
    Model-->>App: Identified Circular Import in `auth_middleware.py` (Line 42) -> `session.py` (Line 18)
    App-->>Dev: Verified Diagnostic Report with Line Numbers
```

---

## 🛠️ Layer 4: Production Tech Stack & Practical Code

### Production Tech Stack
- **Libraries**: `transformers`, `flash-attn`, `vllm`.
- **Framework**: PyTorch Native Complex Number Tensor Operations.

### Production Code: Rotary Positional Embedding (RoPE) in PyTorch

```python
import torch
import torch.nn as nn
from typing import Tuple

class RotaryPositionalEmbedding(nn.Module):
    """
    Production Rotary Positional Embedding (RoPE) using PyTorch complex polar coordinates.
    """
    def __init__(self, dim: int, max_seq_len: int = 131072, theta_base: float = 500000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta_base = theta_base
        
        # 1. Compute theta frequencies: theta_i = 1 / (base^(2i / dim))
        inv_freq = 1.0 / (theta_base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._precompute_freqs_cis(max_seq_len)

    def _precompute_freqs_cis(self, max_seq_len: int):
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq) # [max_seq_len, dim // 2]
        # Form complex polar numbers: e^(i * freqs) = cos(freqs) + i * sin(freqs)
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, start_pos: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        # q, k shape: [Batch, Heads, SeqLen, HeadDim]
        seq_len = q.shape[2]
        freqs_cis = self.freqs_cis[start_pos : start_pos + seq_len]
        
        # Reshape q, k into complex number pairs
        q_complex = torch.view_as_complex(q.float().reshape(*q.shape[:-1], -1, 2))
        k_complex = torch.view_as_complex(k.float().reshape(*k.shape[:-1], -1, 2))
        
        # Apply 2D complex multiplication rotation
        freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(1)
        q_rotated = torch.view_as_real(q_complex * freqs_cis).flatten(3)
        k_rotated = torch.view_as_real(k_complex * freqs_cis).flatten(3)
        
        return q_rotated.type_as(q), k_rotated.type_as(k)

# Verification
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rope = RotaryPositionalEmbedding(dim=64, max_seq_len=8192).to(device)
    dummy_q = torch.randn(2, 8, 128, 64, device=device)
    dummy_k = torch.randn(2, 8, 128, 64, device=device)
    q_rot, k_rot = rope(dummy_q, dummy_k)
    print(f"RoPE Rotated Q Shape: {q_rot.shape}")
```

---

## 🚨 Layer 5: Edge Cases, Failure Modes & Staff-Level War Stories

- **The RoPE Base Frequency Out-of-Distribution Trap ($\theta = 10,000$ vs $500,000$)**:
  - *Symptom*: LLaMA-2 ($\theta=10,000$) produces gibberish when context exceeds 4,096 tokens.
  - *Root Cause*: High-frequency dimensions undergo hundreds of full rotations, causing destructive phase cancellation.
  - *Staff-Level Fix*: Increase base frequency to $\theta = 500,000$ or $1,000,000$ (LLaMA-3 / Qwen-2.5 standard), slowing down high-frequency rotation speed.
- **Learned Positional Embedding Hard Cap**:
  - *Symptom*: GPT-2 / BERT throws `IndexError: index out of range` when passed 2,049 tokens.
  - *Staff-Level Fix*: Deprecate learned absolute tables in favor of **RoPE** or **ALiBi**.
