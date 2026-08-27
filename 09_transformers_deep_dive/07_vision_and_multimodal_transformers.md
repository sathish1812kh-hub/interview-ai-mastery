# 07. Vision Transformers (ViT), Swin & Multimodal LLM Architectures (CLIP, LLaVA)

---

## 🌟 Layer 1: The Intuition & Mental Model (ELI5)

### The Mosaic Jigsaw Puzzle & The Universal Translator
1. **Vision Transformer (ViT - The Mosaic Puzzle)**:
   - For 10 years, computers processed images using Convolutional Neural Networks (CNNs), scanning pixel-by-pixel with tiny sliding magnifying glasses.
   - ViT throws away convolutions. Instead, it takes a photograph and uses scissors to cut it into a grid of **$16 \times 16$ pixel square tiles (Patches)**.
   - It treats each square tile exactly like a **Word** in a sentence!
   - Tile 1 (top-left sky) attends to Tile 49 (bottom-right dog) across the image simultaneously using standard Transformer Self-Attention.
2. **Multimodal Alignment (LLaVA & CLIP - The Two Friends)**:
   - A Vision Encoder (e.g. CLIP/SigLIP) looks at an image and generates visual vectors.
   - A Language LLM (e.g. LLaMA-3) understands only text vectors.
   - A lightweight **Multimodal Projector (A 2-Layer MLP Bridge)** translates the visual vectors into the exact embedding dialect of the LLM, enabling the LLM to "see" and discuss the image as if it were text.

---

## ⚙️ Layer 2: Core Architecture & Under-the-Hood Mechanics

```mermaid
flowchart TD
    subgraph ViTPipeline["Vision Transformer (ViT) Ingestion Pipeline"]
        RawImage["Raw Image: [3, 224, 224]"] --> PatchExtract["Patch Slicing: 16x16 Patches -> N = 196 Patches"]
        PatchExtract --> LinearProj["Linear Projection: Patch Flatten [196, 768]"]
        LinearProj --> PrependCLS["Prepend Learnable [CLS] Token -> [197, 768]"]
        PrependCLS --> AddPos["Add 1D Positional Embeddings E_pos"]
        AddPos --> TransformerEncoder["L x Transformer Encoder Blocks (MHA + MLP)"]
        TransformerEncoder --> CLSOut["Extract Output [CLS] Token"]
        CLSOut --> MLPHead["MLP Classification Head -> Class Logits"]
    end

    subgraph LLaVAPipeline["LLaVA Multimodal LLM Architecture"]
        ImageInput[User Image] --> VisionEnc[CLIP / SigLIP ViT Backbone]
        VisionEnc --> MLPBridge[2-Layer Linear / MLP Vision-to-Language Projector]
        MLPBridge --> VisionTokens["Visual Embeddings: H_v [Tokens: 576, Dim: 4096]"]
        
        UserText["User Prompt: 'Describe this image'"] --> TextEmbed["Text Embeddings: H_t [Tokens: 12, Dim: 4096]"]
        
        VisionTokens & TextEmbed --> Concat["Concatenate [H_v, H_t]"]
        Concat --> DecoderLLM["Autoregressive LLM (LLaMA-3 / Vicuna)"]
        DecoderLLM --> Answer["Generated Text Description"]
    end
```

### 1. Vision Transformer (ViT) Mathematical Formulation
For an image $\mathbf{x} \in \mathbb{R}^{H \times W \times C}$ with patch size $P \times P$:
1. Number of patches: $N = \frac{HW}{P^2}$ (e.g. $\frac{224 \times 224}{16 \times 16} = 196$).
2. Linear Patch Projection: $\mathbf{x}_p \in \mathbb{R}^{N \times (P^2 C)} \cdot \mathbf{E}$ where $\mathbf{E} \in \mathbb{R}^{(P^2 C) \times D}$.
3. Sequence Embedding:
   $$\mathbf{z}_0 = \left[ \mathbf{x}_{\text{class}}; \, \mathbf{x}_p^1 \mathbf{E}; \, \mathbf{x}_p^2 \mathbf{E}; \dots; \, \mathbf{x}_p^N \mathbf{E} \right] + \mathbf{E}_{\text{pos}}$$
4. The sequence of length $N+1$ passes through standard Transformer Encoders.

### 2. CLIP Contrastive Loss (Radford et al., 2021)
Given a batch of $N$ `(image, text)` pairs, CLIP computes cosine similarities across all $N \times N$ pairs.
It maximizes similarity of diagonal matching pairs while minimizing off-diagonal pairs using symmetric cross-entropy:
$$\mathcal{L}_{\text{CLIP}} = \frac{1}{2} \left( \mathcal{L}_{\text{image}\to\text{text}} + \mathcal{L}_{\text{text}\to\text{image}} \right)$$

---

## 🏢 Layer 3: Real-Time Production Use Case & System Architecture

### Scenario: Real-Time Autonomous Retail Checkout Vision Agent
Processing an overhead 4K store camera feed to detect grocery cart items, read small price labels, and compute final invoice in $<200\text{ms}$.

```mermaid
sequenceDiagram
    autonumber
    actor Shopper as Customer at Self-Checkout
    participant Cam as Overhead 4K Camera Feed
    participant Preproc as Decord / OpenCV Patch Preprocessor
    participant ViT as SigLIP Vision Transformer (ViT-SO400M)
    participant Projector as Multimodal MLP Projector
    participant VLM as LLaVA-LLaMA-3-8B VLM Engine

    Cam->>Preproc: Ingest High-Res Frame
    Preproc->>ViT: Sliced Grid: 4x Sub-image Patches (AnyRes)
    ViT->>ViT: Extract 1,152 High-Density Visual Feature Tokens
    ViT->>Projector: Forward Visual Feature Tensors
    Projector->>VLM: Injected Visual Tokens + System Prompt ("Identify all items and quantities")
    VLM-->>VLM: Autoregressive Decode with Function Calling
    VLM-->>Shopper: "Detected: 2 Organic Honeycrisp Apples ($3.50), 1 Almond Milk ($4.20). Total: $7.70."
```

---

## 🛠️ Layer 4: Production Tech Stack & Practical Code

### Production Stack
- **Backbones**: `timm` (PyTorch Image Models), `open-clip-torch`, `transformers`.
- **Multimodal Engines**: `LLaVA`, `vLLM` (Multimodal serving support), `Qwen2-VL`.

### Production Example: Complete Vision Transformer (ViT) Patch Embedding & Transformer Block in PyTorch

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class PatchEmbedding(nn.Module):
    """
    Slices an image into non-overlapping PxP patches and projects them to embedding dimension D.
    Implemented efficiently via a 2D Convolution with stride equal to patch size.
    """
    def __init__(self, in_channels: int = 3, patch_size: int = 16, emb_dim: int = 768):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=emb_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input shape: [Batch, 3, H, W]
        x = self.proj(x) # [Batch, emb_dim, H/P, W/P]
        x = x.flatten(2).transpose(1, 2) # [Batch, NumPatches, emb_dim]
        return x


class VisionTransformerBackbone(nn.Module):
    """
    Complete standalone Vision Transformer (ViT) Feature Extractor.
    """
    def __init__(self, img_size: int = 224, patch_size: int = 16, emb_dim: int = 768, depth: int = 6, n_heads: int = 12):
        super().__init__()
        self.patch_embed = PatchEmbedding(in_channels=3, patch_size=patch_size, emb_dim=emb_dim)
        num_patches = (img_size // patch_size) ** 2
        
        # Learnable [CLS] token and 1D Position Embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, emb_dim) * 0.02)
        
        # Transformer Encoder Blocks
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim,
            nhead=n_heads,
            dim_feedforward=emb_dim * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        # 1. Patch Embedding
        patches = self.patch_embed(x) # [B, 196, 768]
        
        # 2. Prepend CLS token and Add Positional Embedding
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, patches], dim=1) # [B, 197, 768]
        x = x + self.pos_embed
        
        # 3. Transformer Forward Pass
        x = self.transformer(x)
        x = self.norm(x)
        
        # 4. Return [CLS] representation for classification/projector
        return x[:, 0]


# Verification & Sanity Check
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vit = VisionTransformerBackbone(img_size=224, patch_size=16, emb_dim=768, depth=4, n_heads=8).to(device)
    
    dummy_img = torch.randn(2, 3, 224, 224, device=device)
    features = vit(dummy_img)
    print(f"Input Image: {dummy_img.shape} -> ViT Output Features: {features.shape}")
    assert features.shape == (2, 768), "Incorrect ViT CLS output feature shape!"
```

---

## 🚨 Layer 5: Edge Cases, Failure Modes & Staff-Level War Stories

### 1. High-Resolution Quadratic Patch Explosion
- **What happens**: Slicing a 4K image ($3840 \times 2160$) into $16 \times 16$ patches yields **32,400 visual tokens**. Passing 32,400 tokens into self-attention requires 100GB of VRAM for a single image, causing instant failure.
- **Production Solution**: Use **Dynamic AnyRes Slicing (as in LLaVA-1.6 and Qwen2-VL)**:
  - Downsample the global image to $336 \times 336$ (1 patch), and extract only high-resolution crops for zoomed sub-regions.
  - Implement a **2D Spatial Pixel Unshuffle / Downsampling Resampler** to merge every $2 \times 2$ patch neighborhood into 1 token ($4\times$ token reduction).

### 2. Lack of Inductive Bias on Small Datasets
- **What happens**: Unlike CNNs (which natively encode translation invariance and spatial locality), ViT has zero built-in assumptions about 2D image physics. Training ViT from scratch on tiny datasets (e.g. 5,000 images) results in severe overfitting and 40% worse accuracy than a basic ResNet.
- **Staff-Level Fix**: Never train ViT from scratch on small datasets. Always fine-tune pre-trained weights (e.g. Google ViT / SigLIP pre-trained on JFT-300M / LAION-5B).
