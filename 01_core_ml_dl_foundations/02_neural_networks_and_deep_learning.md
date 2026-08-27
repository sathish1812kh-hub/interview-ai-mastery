# 02. Neural Networks & Deep Learning Foundations

---

## 🌟 Layer 1: The Intuition & Mental Model (ELI5)

- **The Big Picture**: Deep Learning builds a hierarchical assembly line of artificial neurons to automatically learn high-level representations from raw, unstructured data (images, audio, text).
- **The Single Neuron (The Digital Voting Committee)**:
  - Takes multiple input signals ($x_1, x_2$), weights them by importance ($w_1, w_2$), adds an inherent personal bias ($b$), and fires a signal only if the total crosses an activation threshold.
- **Deep Hierarchies (The Detective Team)**:
  - **Early Layers**: Learn simple primitives (micro-edges, corners, pixel gradients).
  - **Middle Layers**: Combine edges into geometric textures (circles, grids, fabric patterns).
  - **Deepest Layers**: Synthesize textures into complex semantic objects (faces, cars, tumors).
- **Backpropagation (The Mathematical Blame Assignment)**:
  - When the output layer makes an error, the calculus chain rule distributes blame backward layer-by-layer, tuning every weight in the network.
- **Why It Matters**: Forms the foundational bedrock of all modern Computer Vision (CNNs), Speech (Conformers), and LLMs (Transformers).

---

## ⚙️ Layer 2: Deep Theory & Under-the-Hood Mechanics

```mermaid
flowchart LR
    subgraph NeuronForward["1. Forward Propagation"]
        Inputs["Inputs: x in R^D"] --> Affine["Affine Transform: z = W*x + b"]
        Affine --> NonLinear["Non-Linearity: a = sigma(z)"]
        NonLinear --> LayerOut["Layer Output a^(l)"]
    end

    subgraph BackpropChain["2. Backward Propagation (Chain Rule)"]
        Loss["Loss: L(y, y_hat)"] --> dL_da["dL / da^(l)"]
        dL_da --> dL_dz["delta^(l) = (dL/da^(l)) * sigma'(z^(l))"]
        dL_dz --> dL_dW["dL / dW^(l) = delta^(l) * (a^(l-1))^T"]
        dL_dz --> dL_db["dL / db^(l) = delta^(l)"]
        dL_dz --> PassBack["dL / da^(l-1) = (W^(l))^T * delta^(l)"]
    end
```

### 1. Mathematical Formulation of an Artificial Neuron
- **Affine Transformation**:
  $$z = \mathbf{w}^T \mathbf{x} + b = \sum_{j=1}^D w_j x_j + b$$
- **Activation Output**:
  $$a = \sigma(z) = \sigma(\mathbf{w}^T \mathbf{x} + b)$$
  - $\mathbf{w} \in \mathbb{R}^D$: Synaptic weight vector.
  - $b \in \mathbb{R}$: Bias scalar (shifts activation threshold).
  - $\sigma(\cdot)$: Non-linear activation function.

### 2. Modern Activation Functions Taxonomy
- **Sigmoid**:
  - Formula: $\sigma(z) = \frac{1}{1 + e^{-z}}$ | Range: $(0, 1)$
  - Pros/Cons: Historically used for binary outputs; suffers from vanishing gradients at $|z| > 4$ ($\sigma'(z) \approx 0$).
- **Tanh (Hyperbolic Tangent)**:
  - Formula: $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$ | Range: $(-1, 1)$
  - Pros/Cons: Zero-centered output helps gradient descent; still suffers from saturation.
- **ReLU (Rectified Linear Unit)**:
  - Formula: $f(z) = \max(0, z)$ | Derivative: $f'(z) = 1 \text{ if } z > 0 \text{ else } 0$
  - Pros/Cons: Blazing fast compute, non-saturating gradients for $z > 0$; risks "Dying ReLU" if weights drive $z < 0$ permanently.
- **Leaky ReLU / PReLU**:
  - Formula: $f(z) = \max(\alpha z, z)$ where $\alpha \approx 0.01$ (or learnable in PReLU).
  - Pros/Cons: Eliminates dying ReLU by maintaining small non-zero gradient in negative regime.
- **GELU (Gaussian Error Linear Unit - Hendrycks & Gimpel)**:
  - Formula: $\text{GELU}(x) = x \Phi(x) = x P(X \le x)$ where $X \sim \mathcal{N}(0, 1)$
  - Approximation: $0.5x \left( 1 + \tanh\left(\sqrt{\frac{2}{\pi}} (x + 0.044715 x^3)\right) \right)$
  - Standard in: BERT, GPT-3, RoBERTa.
- **Swish / SiLU (Sigmoid Linear Unit - Ramachandran et al.)**:
  - Formula: $f(x) = x \cdot \sigma(\beta x)$ | Standard in: LLaMA (SwiGLU), EfficientNet.

### 3. Step-by-Step Backpropagation Calculus (Matrix Form)
For an $L$-layer neural network with loss $\mathcal{L}$:
1. **Output Layer Error ($\delta^{(L)}$)**:
   $$\delta^{(L)} = \nabla_{a^{(L)}} \mathcal{L} \odot \sigma'\left(z^{(L)}\right)$$
2. **Backpropagating Error to Layer $l$**:
   $$\delta^{(l)} = \left( (W^{(l+1)})^T \delta^{(l+1)} \right) \odot \sigma'\left(z^{(l)}\right)$$
3. **Weight and Bias Gradients**:
   $$\frac{\partial \mathcal{L}}{\partial W^{(l)}} = \delta^{(l)} \left(a^{(l-1)}\right)^T, \quad \frac{\partial \mathcal{L}}{\partial b^{(l)}} = \delta^{(l)}$$

### 4. Architectural Families Comparison
- **CNNs (Convolutional Neural Networks)**:
  - Key Principles: Local connectivity, Parameter sharing, Spatial translation equivariance.
  - Core Operations: 2D Convolution ($S(i,j) = (I * K)(i,j) = \sum \sum I(i-m, j-n)K(m,n)$), Max Pooling.
- **RNNs / LSTMs (Recurrent Networks)**:
  - Key Principle: Sequential recurrence ($h_t = f(W_h h_{t-1} + W_x x_t)$).
  - Flaw: $O(N)$ sequential operations prevent parallelization; exploding/vanishing gradients over long time horizons.
- **Transformers (Self-Attention)**:
  - Key Principle: All-to-all token attention ($\text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$).
  - Advantage: $O(1)$ sequential operations; full parallelization across sequence length during training.

---

## 🏢 Layer 3: Real-Time Production Use Case & System Architecture

### Scenario: Real-Time Industrial Defect Detection Vision Pipeline (100 FPS / 10ms SLA)

```mermaid
sequenceDiagram
    autonumber
    actor Sensor as Line Scan Camera (100 FPS)
    participant Ingest as GStreamer / RTSP Pipeline
    participant GPU_Mem as CUDA Pinned Memory
    participant Engine as TensorRT Inference (ConvNeXt-FPN Backbone)
    participant Actuator as Industrial PLC Pneumatic Arm

    Sensor->>Ingest: Stream Raw 4K Image Frame
    Ingest->>GPU_Mem: Zero-Copy DMA Transfer to GPU SRAM
    GPU_Mem->>Engine: Input Tensor [1, 3, 512, 512] (FP16)
    Engine->>Engine: Deep Convolutional Feature Extraction (Latency: 4.8ms)
    Engine-->>Actuator: Bounding Box: [Defect: Micro-Crack, Confidence: 0.982, Loc: (x=240, y=180)]
    Actuator->>Actuator: Trigger Pneumatic Valve (Eject Defective Part in 2.1ms)
```

---

## 🛠️ Layer 4: Production Tech Stack & Practical Code

### Production Tech Stack
- **Frameworks**: `PyTorch 2.x` (`torch.compile`), `TorchVision`, `PyTorch Lightning`.
- **Inference Optimization**: `TensorRT`, `ONNX Runtime`, `Triton Inference Server`.
- **Hardware Acceleration**: `CUDA 12.x`, `cuDNN 9.x`.

### Production Code: Custom PyTorch Multi-Head Self-Attention Layer with Causal Masking

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ProductionMultiHeadAttention(nn.Module):
    """
    Fused Multi-Head Self-Attention layer with Causal Masking support.
    """
    def __init__(self, d_model: int = 512, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        
        # Fused projection for Q, K, V
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        
        # 1. Project and reshape to [3, Batch, Heads, SeqLen, HeadDim]
        qkv = self.qkv_proj(x)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # 2. Scaled Dot-Product Attention via PyTorch hardware-accelerated SDPA
        out = F.scaled_dot_product_attention(
            query=q,
            key=k,
            value=v,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=is_causal
        )
        
        # 3. Permute and project out to [Batch, SeqLen, d_model]
        out = out.permute(0, 2, 1, 3).contiguous().reshape(batch_size, seq_len, self.d_model)
        return self.out_proj(out)

# Verification
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mha = ProductionMultiHeadAttention(d_model=512, n_heads=8).to(device)
    dummy_tensor = torch.randn(4, 64, 512, device=device)
    output = mha(dummy_tensor)
    print(f"MHA Forward Success! Output shape: {output.shape}")
```

---

## 🚨 Layer 5: Edge Cases, Failure Modes & Staff-Level War Stories

- **Vanishing Gradients in Deep Stacks**:
  - *Symptom*: Weights in layers 1–10 receive zero gradient updates during training.
  - *Root Cause*: Consecutive saturating non-linearities (Sigmoid/Tanh) multiplying gradients $\ll 1.0$ through 50 layers.
  - *Staff-Level Fix*: Enforce **Residual Skip Connections ($x + F(x)$)**, **He/Kaiming Weight Initialization**, and **Pre-RMSNorm**.
- **Dead ReLU Neurons**:
  - *Symptom*: 35% of neurons in hidden layers output 0 for all validation inputs.
  - *Root Cause*: High learning rate causes a large negative gradient update, permanently knocking bias $b$ negative ($z < 0 \implies \nabla = 0$).
  - *Staff-Level Fix*: Switch to **GELU**, **SwiGLU**, or **Leaky ReLU ($\alpha=0.01$)**.
- **Quadratic Attention Memory Explosion**:
  - *Symptom*: Doubling sequence length from 8k to 16k causes an instant $4\times$ memory spike and CUDA OOM.
  - *Root Cause*: Standard attention computes full $S \times S$ intermediate matrix in GPU HBM ($O(S^2)$ memory).
  - *Staff-Level Fix*: Enforce **FlashAttention-2 / FlashAttention-3** (online tiled SRAM softmax computation).
