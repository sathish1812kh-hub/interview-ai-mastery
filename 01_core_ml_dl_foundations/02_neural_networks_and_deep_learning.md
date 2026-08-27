# 02. Neural Networks & Deep Learning Foundations

---

## 🌟 Layer 1: The Intuition & Mental Model (Developer Perspective)

- **The Big Picture**: Deep Learning constructs a Directed Acyclic Graph (DAG) of matrix multiplications and non-linear mathematical operations (PyTorch Computational Graph) that automatically discovers complex feature representations from raw tensor data.
- **The Micro-Neuron (The Differentiable Unit)**:
  - Takes input tensor $\mathbf{x} \in \mathbb{R}^D$, computes dot product with weight tensor $\mathbf{w}$, adds bias scalar $b$, and passes through an activation kernel $\sigma(z)$.
- **Deep Feature Representation Pipeline (Image Processing & Audio Spectra)**:
  - **Early Layers**: Act as edge detection filters (Sobel / Gabor kernel equivalents extracting pixel gradients).
  - **Middle Layers**: Synthesize edges into geometric textures and coordinate grids.
  - **Deep Layers**: Combine textures into semantic domain concepts (e.g. OCR text characters, vehicle bounding boxes, voice phonemes).
- **Backpropagation (Automated Reverse-Mode Differentiation)**:
  - Computes $\nabla_W \mathcal{L}$ by traversing the PyTorch `grad_fn` computational graph in reverse using the multivariable calculus chain rule.
- **Why It Matters**: Powers modern Computer Vision (ConvNeXt/ViT), Speech Transcription (Whisper), and Large Language Models (Transformers).

---

## ⚙️ Layer 2: Deep Theory & Under-the-Hood Mechanics

```mermaid
flowchart LR
    subgraph PyTorchForwardGraph["1. Forward Pass (PyTorch Tensor Graph)"]
        InputTensor["Input Tensor: x in R^{B x D}"] --> LinearOp["Linear Op: z = x @ W^T + b"]
        LinearOp --> ActivationOp["Activation: a = GELU(z) / SwiGLU(z)"]
        ActivationOp --> LossOp["Loss Op: L = CrossEntropy(a, y)"]
    end

    subgraph PyTorchBackwardGraph["2. Backward Pass (Reverse-Mode Autodiff)"]
        LossOp --> dL_da["dL / da = grad_fn(Loss)"]
        dL_da --> dL_dz["delta = (dL/da) * sigma'(z)"]
        dL_dz --> dL_dW["dL / dW = delta^T @ x"]
        dL_dz --> dL_db["dL / db = sum(delta, dim=0)"]
    end
```

### 1. Mathematical Formulation of an Artificial Neuron
- **Affine Matrix Transformation**:
  $$z = \mathbf{w}^T \mathbf{x} + b = \sum_{j=1}^D w_j x_j + b$$
- **Activation Output**:
  $$a = \sigma(z) = \sigma(\mathbf{w}^T \mathbf{x} + b)$$
  - $\mathbf{w} \in \mathbb{R}^D$: Synaptic weight vector.
  - $b \in \mathbb{R}$: Bias scalar (shifts activation threshold).
  - $\sigma(\cdot)$: Non-linear activation kernel.

### 2. Modern Activation Functions Taxonomy
- **Sigmoid**: $\sigma(z) = \frac{1}{1 + e^{-z}}$ | Range $(0, 1)$. Vanishes for $|z| > 4$ ($\sigma'(z) \to 0$).
- **ReLU (Rectified Linear Unit)**: $f(z) = \max(0, z)$. Fastest compute, but vulnerable to "Dying ReLU" when $z < 0$.
- **Leaky ReLU**: $f(z) = \max(\alpha z, z) \quad (\alpha=0.01)$. Maintains non-zero gradient for negative inputs.
- **GELU (Gaussian Error Linear Unit - Hendrycks & Gimpel)**:
  $$\text{GELU}(x) = x \Phi(x) = x P(X \le x) \approx 0.5x \left( 1 + \tanh\left(\sqrt{\frac{2}{\pi}} (x + 0.044715 x^3)\right) \right)$$
  - Standard in: BERT, GPT-3, RoBERTa.
- **Swish / SiLU**: $f(x) = x \cdot \sigma(\beta x)$. Standard in modern LLaMA architectures (SwiGLU).

### 3. Step-by-Step Backpropagation Calculus (Matrix Form)
For an $L$-layer network with empirical loss $\mathcal{L}$:
1. **Output Layer Error ($\delta^{(L)}$)**:
   $$\delta^{(L)} = \nabla_{a^{(L)}} \mathcal{L} \odot \sigma'\left(z^{(L)}\right)$$
2. **Backpropagating Error to Layer $l$**:
   $$\delta^{(l)} = \left( (W^{(l+1)})^T \delta^{(l+1)} \right) \odot \sigma'\left(z^{(l)}\right)$$
3. **Parameter Gradient Accumulation**:
   $$\frac{\partial \mathcal{L}}{\partial W^{(l)}} = \delta^{(l)} \left(a^{(l-1)}\right)^T, \quad \frac{\partial \mathcal{L}}{\partial b^{(l)}} = \delta^{(l)}$$

### 4. Architectural Comparison: CNNs vs RNNs vs Transformers
- **CNNs (Convolutional Neural Networks)**: Uses sliding 2D convolution kernels with spatial weight sharing ($S(i,j) = (I * K)(i,j)$). Receptive field grows linearly with depth.
- **RNNs / LSTMs**: Sequential recurrence ($h_t = \tanh(W_h h_{t-1} + W_x x_t)$). Suffers from sequential bottleneck ($O(N)$ serial operations) and gradient vanishing over long horizons.
- **Transformers (Self-Attention)**: Replaces recurrence with parallel all-to-all token attention ($\text{Softmax}(QK^T/\sqrt{d_k})V$), allowing $O(1)$ sequential complexity during training.

---

## 🏢 Layer 3: Real-Time Production Use Case & System Architecture

### Scenario: Real-Time Industrial Defect Vision Inspection on NVIDIA Jetson / Triton (<10ms SLA)

```mermaid
sequenceDiagram
    autonumber
    actor Camera as 4K Industrial Camera (100 FPS)
    participant Ingest as GStreamer RTSP Ingestion Pipeline
    participant GPUMem as CUDA Pinned Shared Memory
    participant TensorRT as TensorRT Engine (ConvNeXt-FPN Backbone)
    participant PLC as Industrial PLC Pneumatic Actuator

    Camera->>Ingest: Ingest 4K Video Stream Frame
    Ingest->>GPUMem: Zero-Copy DMA Transfer into GPU SRAM
    GPUMem->>TensorRT: Input Tensor [1, 3, 512, 512] (FP16)
    TensorRT->>TensorRT: Deep Convolutional Feature Extraction (Execution: 4.2ms)
    TensorRT-->>PLC: Bounding Box: [Defect: Micro-Crack, Conf: 0.984, Coord: (x=210, y=145)]
    PLC->>PLC: Fire Pneumatic Valve to Eject Defective Silicon Wafer in 2.5ms
```

---

## 🛠️ Layer 4: Production Tech Stack & Practical Code

### Production Tech Stack
- **Frameworks**: `PyTorch 2.x` (`torch.compile`), `TorchVision`, `PyTorch Lightning`.
- **Inference Runtimes**: `TensorRT`, `ONNX Runtime`, `Triton Inference Server`.
- **Hardware Acceleration**: `CUDA 12.x`, `cuDNN 9.x`.

### Production Code: PyTorch Scaled Dot-Product Multi-Head Self-Attention Layer

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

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
  - *Symptom*: Weights in early layers 1–10 receive zero gradient updates during training.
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
