# 02. Positional Encodings, RoPE (Rotary Position Embeddings) & Context Scaling

---

## 🌟 Layer 1: The Intuition & Mental Model (ELI5)

### The Clock Hand & The Mile Marker
1. **The Permutation Problem**:
   - Unlike RNNs that read words one by one, Self-Attention processes all words simultaneously ($O(1)$ sequential operations).
   - To an un-indexed Transformer, `"Dog bites man"` and `"Man bites dog"` produce identical representations because it has zero concept of order.
2. **Absolute Positional Encodings (The Highway Mile Markers)**:
   - You paint a mile marker on each word: Word 1 gets Marker 1, Word 2 gets Marker 2.
   - *The Flaw*: If your model only saw 2,048 mile markers during training, when it sees Marker 2,049, it has no idea what that number means and panics.
3. **RoPE - Rotary Position Embeddings (The Clock Hands / Radar Compass)**:
   - Instead of adding a fixed number to the word vector, RoPE **rotates** the vector in a 2D complex plane like a clock hand.
   - Word at position $m$ rotates by angle $m\theta$. Word at position $n$ rotates by $n\theta$.
   - When the Query and Key interact ($Q K^T$), the dot product depends **only on the relative angle difference $(m - n)\theta$**, not their absolute positions!
   - This allows models like **LLaMA 3, Mistral, and Qwen** to scale from 8k to 128k tokens effortlessly.

---

## ⚙️ Layer 2: Core Architecture & Under-the-Hood Mechanics

```mermaid
flowchart TD
    subgraph PositionalEncodingEvolution["Positional Encoding Family Tree"]
        Sinusoidal["1. Sinusoidal Absolute (Vaswani 2017)\nsin/cos fixed frequencies"] --> Learned["2. Learned 1D Embeddings (BERT, GPT-2)\nLookup Table W_pos"]
        Learned --> Relative["3. Relative Positional (T5, Transformer-XL)\nBias added to Attention Matrix"]
        Relative --> ALiBi["4. ALiBi (Press et al. 2021)\nLinear distance penalty on QK^T"]
        Relative --> RoPE["5. RoPE: Rotary Positional Embedding (Su et al. 2021)\n2D Plane Vector Rotations (LLaMA 3, Gemma, Qwen)"]
        RoPE --> YaRN["6. YaRN & NTK-Aware Scaling\nFrequency interpolation for 128k+ long context"]
    end

    subgraph RoPEMath["Rotary Positional Embedding Mechanics"]
        InputVector["2D Sub-vector: (x1, x2) at position m"] --> RotationMatrix["Multiply by Rotation Matrix R_theta,m:\n[cos(m*theta), -sin(m*theta)]\n[sin(m*theta),  cos(m*theta)]"]
        RotationMatrix --> RotatedVector["Rotated Vector (x1', x2')"]
        RotatedVector --> InvariantDotProduct["Dot Product <R_m q, R_n k> = g(q, k, m-n)"]
    end
```

### 1. Mathematical Formulation of RoPE
For a vector $\mathbf{x} = (x_1, x_2, \dots, x_d)^T$, group elements into $d/2$ pairs: $(x_{2i-1}, x_{2i})$.
Each pair is rotated by angle $m \theta_i$ where $\theta_i = 10000^{-2(i-1)/d}$:
$$R_{\Theta, m}^d = \text{diag}\left( R_{\theta_1, m}, R_{\theta_2, m}, \dots, R_{\theta_{d/2}, m} \right)$$
$$R_{\theta_i, m} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix}$$
When computing attention:
$$\langle R_{\Theta, m}^d \mathbf{q}, R_{\Theta, n}^d \mathbf{k} \rangle = \mathbf{q}^T (R_{\Theta, m}^d)^T R_{\Theta, n}^d \mathbf{k} = \mathbf{q}^T R_{\Theta, n-m}^d \mathbf{k}$$
The attention score is strictly a function of the relative distance $(n - m)$.

### 2. Long-Context Scaling: Linear RoPE vs NTK-Aware vs YaRN
When extending context from $L = 8\text{k}$ to $L' = 128\text{k}$ (scale factor $s = 16$):
- **Linear RoPE Interpolation**: Scales positions $m \rightarrow m / s$. Compresses all frequencies equally, blurring high-frequency local relationships.
- **NTK-Aware Scaling**: Scales high frequencies less and low frequencies more, preserving local grammar while extending global horizon.
- **YaRN (Yet another RoPE extensioN)**: Applies temperature correction to attention logits to prevent entropy collapse across 128k+ tokens.

---

## 🏢 Layer 3: Real-Time Production Use Case & System Architecture

### Scenario: 128k-Token Financial SEC 10-K Cross-Document Audit Engine
Auditing a 128,000-token financial disclosure with RoPE base frequency scaling ($\theta = 500,000$) to locate change-of-control covenants.

```mermaid
sequenceDiagram
    autonumber
    actor Auditor as Financial Compliance Officer
    participant App as Document Analysis Service
    participant RoPELayer as RoPE Scaling Engine (theta=500k)
    participant Model as LLaMA-3-8B-Instruct (128k Window)

    Auditor->>App: Upload 120-page 10-K Filing + Query: "Find all debt covenants in Subsidiary B"
    App->>App: Tokenize 115,000 Tokens
    App->>RoPELayer: Generate Rotary Frequencies (Base theta=500,000)
    RoPELayer->>Model: Inject RoPE Rotated Q and K Tensors
    Model->>Model: Compute Self-Attention across 115k Context without Position Confusion
    Model-->>App: Extracted Section 4.2 Debt Limitation Clause (Position: 84,210)
    App-->>Auditor: Verified Result with Exact Page Offset
```

---

## 🛠️ Layer 4: Production Tech Stack & Practical Code

### Production Stack
- **Libraries**: `transformers`, `flash-attn`, `vllm`.
- **Framework**: PyTorch Native Complex Number Rotations.

### Production Example: High-Efficiency Rotary Position Embedding (RoPE) in PyTorch

```python
import torch
import torch.nn as nn
from typing import Tuple

class RotaryPositionalEmbedding(nn.Module):
    """
    Production-grade Rotary Positional Embedding (RoPE) using PyTorch complex tensors.
    """
    def __init__(self, dim: int, max_seq_len: int = 131072, theta_base: float = 500000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta_base = theta_base
        
        # 1. Compute theta frequencies: theta_i = 1 / (base^(2i / dim))
        inv_freq = 1.0 / (theta_base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        
        # 2. Precompute cos and sin tables for maximum inference speed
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
        
        # Reshape q, k into complex numbers (pairs of real coordinates)
        q_complex = torch.view_as_complex(q.float().reshape(*q.shape[:-1], -1, 2))
        k_complex = torch.view_as_complex(k.float().reshape(*k.shape[:-1], -1, 2))
        
        # Apply 2D rotation via complex multiplication
        # Broadcast freqs_cis [SeqLen, Dim//2] across Batch and Heads
        freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(1)
        q_rotated = torch.view_as_real(q_complex * freqs_cis).flatten(3)
        k_rotated = torch.view_as_real(k_complex * freqs_cis).flatten(3)
        
        return q_rotated.type_as(q), k_rotated.type_as(k)

# Verification & Sanity Check
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rope = RotaryPositionalEmbedding(dim=64, max_seq_len=8192).to(device)
    
    dummy_q = torch.randn(2, 8, 128, 64, device=device) # [B, Heads, S, HeadDim]
    dummy_k = torch.randn(2, 8, 128, 64, device=device)
    
    q_rot, k_rot = rope(dummy_q, dummy_k)
    print(f"Original Q: {dummy_q.shape} -> RoPE Q: {q_rot.shape}")
    assert q_rot.shape == dummy_q.shape, "RoPE rotation altered tensor shapes!"
```

---

## 🚨 Layer 5: Edge Cases, Failure Modes & Staff-Level War Stories

### 1. The RoPE Base Frequency Out-of-Distribution Trap ($\theta = 10,000$ vs $500,000$)
- **What happens**: LLaMA-1 and LLaMA-2 used a base frequency $\theta = 10,000$. When evaluating inputs at position 16,000, high-frequency dimensions complete hundreds of full rotations, causing phase cancellation where the model can no longer distinguish position 16,000 from position 200.
- **Production Solution**: Modern models (LLaMA-3, Qwen-2.5) increase the base frequency to $\theta = 500,000$ or $1,000,000$, slowing the rotation speed of high frequencies and preventing phase overlap across 128k+ tokens.

### 2. Learned Positional Embedding Hard Cap
- **What happens**: Models with learned positional embeddings (BERT, GPT-2) strictly hardcode a weight table of size $[512, d]$ or $[2048, d]$. Passing a prompt with 2,049 tokens throws an index out-of-bounds error at runtime.
- **Staff-Level Standard**: Modern production LLMs have completely deprecated learned positional embeddings in favor of **RoPE** or **ALiBi**.
