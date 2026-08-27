# 07. Vision & Multimodal Transformers: ViT, CLIP, LLaVA & Cross-Modal Attention

---

## 🌟 Layer 1: The Intuition & Mental Model (Developer Perspective)

- **The Big Picture**: Feeding images, video frames, and audio spectrograms directly into standard Transformer LLMs by slicing continuous 2D/3D pixel matrices into discrete 1D sequence tokens.
- **The Vision Transformer (ViT - Dosovitskiy et al.)**:
  - Takes a $224 \times 224 \times 3$ RGB image and slices it into a grid of non-overlapping $16 \times 16$ pixel patches ($14 \times 14 = 196$ patches total).
  - Flattens each patch ($16 \times 16 \times 3 = 768$ numbers) and linearly projects it into a $D$-dimensional vector.
  - To a Transformer backbone, **an image is simply a 196-token sequence of code/text**.
- **LLaVA (Large Language and Vision Assistant - Multimodal Projector)**:
  - Takes visual tokens from a pre-trained Vision Encoder (CLIP-ViT) and passes them through a 2-layer MLP Projection Adapter ($W_v$).
  - Projects visual tokens into the **exact same embedding space** as text tokens, allowing LLaMA 3 to "see" images as regular prefix tokens.
- **Why It Matters**: Powers automated UI code generation (Screenshot $\to$ React code), document OCR extraction, and visual debugging tools.

---

## ⚙️ Layer 2: Deep Theory & Under-the-Hood Mechanics

```mermaid
flowchart TD
    subgraph ViTPipeline["1. Vision Transformer (ViT) Patch Pipeline"]
        RawImage["Raw RGB Image: H x W x C (e.g. 224x224x3)"] --> PatchSlice["Patch Slicing: Grid of (P x P) Patches (P=16)"]
        PatchSlice --> Flatten["Flatten Patches: N = (HW / P^2) = 196 Tokens"]
        Flatten --> LinearProj["Linear Projection E in R^{(P^2*C) x D}"]
        LinearProj --> AddCLS["Prepend [CLS] Token + Add 1D Positional Embeddings"]
        AddCLS --> ViTBlocks["Standard Transformer Encoder Blocks (Self-Attention)"]
    end

    subgraph LLaVAPipeline["2. LLaVA Multimodal Alignment Pipeline"]
        VisionTokens["Visual Embeddings Z_v from CLIP (196 x 1024)"] --> MultiModalProj["2-Layer MLP Projector W_v (1024 -> 4096)"]
        MultiModalProj --> AlignedVisual["Aligned Visual Tokens H_v in R^{196 x 4096}"]
        TextTokens["Text Prompt Tokens H_q in R^{L x 4096}"] --> Concatenate["Concatenate: [H_v ; H_q]"]
        Concatenate --> AutoregressiveLLM["LLaMA-3-8B Autoregressive Decoder"]
        AutoregressiveLLM --> OutputResponse["Generated Text: 'This UI contains a broken CSS flexbox...'"]
    end
```

### 1. Mathematical Mechanics of ViT Patch Tokenization
Given an image $I \in \mathbb{R}^{H \times W \times C}$ and patch resolution $P \times P$:
- Total token sequence length:
  $$N = \frac{H \cdot W}{P^2} \quad (\text{e.g. } \frac{224 \times 224}{16 \times 16} = 196 \text{ tokens})$$
- Patch embedding projection:
  $$\mathbf{z}_0 = \left[ \mathbf{x}_{\text{class}}; \, \mathbf{x}_p^1 \mathbf{E}; \, \mathbf{x}_p^2 \mathbf{E}; \dots; \, \mathbf{x}_p^N \mathbf{E} \right] + \mathbf{E}_{\text{pos}}$$
  where $\mathbf{E} \in \mathbb{R}^{(P^2 C) \times D}$ and $\mathbf{E}_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}$.

### 2. CLIP Contrastive Dual-Encoder Alignment (Radford et al., 2021)
- Encodes image batch $I$ with Vision Encoder $f(I)$ and text batch $T$ with Text Encoder $g(T)$.
- Projects both to normalized embedding vectors $\mathbf{u}_i \in \mathbb{R}^d, \mathbf{v}_i \in \mathbb{R}^d$ ($||\mathbf{u}|| = ||\mathbf{v}|| = 1$).
- Symmetric InfoNCE Loss:
  $$\mathcal{L}_{\text{CLIP}} = -\frac{1}{2B} \sum_{i=1}^B \left( \log \frac{\exp(\mathbf{u}_i \cdot \mathbf{v}_i / \tau)}{\sum_{j=1}^B \exp(\mathbf{u}_i \cdot \mathbf{v}_j / \tau)} + \log \frac{\exp(\mathbf{v}_i \cdot \mathbf{u}_i / \tau)}{\sum_{j=1}^B \exp(\mathbf{v}_j \cdot \mathbf{u}_i / \tau)} \right)$$

### 3. Dynamic High-Resolution AnyRes Slicing
To prevent downsampling high-resolution $4\text{K}$ architecture diagrams or code screenshots to $224 \times 224$:
- Slices the high-res image into a dynamic $2 \times 2$ grid of sub-images plus a downsampled global overview thumbnail.
- Passes all 5 crops through ViT, generating $5 \times 196 = 980$ visual tokens to preserve crisp code text.

---

## 🏢 Layer 3: Real-Time Production Use Case & System Architecture

### Scenario: Automated UI Bug & Figma-to-React Code Synthesizer (Vision LLM)

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Frontend Developer
    participant Ingest as Image Ingestion API
    participant CLIP as CLIP-ViT-L/14 (Patch Tokenizer)
    participant Proj as MLP Multimodal Projector
    participant LLM as LLaVA / Claude 3.5 Sonnet

    Dev->>Ingest: Upload UI Bug Screenshot (1920x1080) + "Generate Tailwind React code"
    Ingest->>Ingest: AnyRes Crop: 4 Local Patches + 1 Global Overview
    Ingest->>CLIP: Forward Image Crops -> Extract 980 Vision Tokens
    CLIP->>Proj: Project Visual Channels: 1024 -> 4096 (LLM Hidden Dimension)
    Proj->>LLM: Prepend 980 Visual Tokens to User Prompt
    LLM->>LLM: Autoregressive Decoder Cross-Attends to Visual Layout Tokens
    LLM-->>Dev: Return Clean Tailwind React Component (`<div className="flex justify-between...">`)
```

---

## 🛠️ Layer 4: Production Tech Stack & Practical Code

### Production Tech Stack
- **Vision Transformers**: `timm` (PyTorch Image Models), `torchvision`.
- **Multimodal Models**: `transformers` (`LlavaForConditionalGeneration`, `CLIPModel`).

### Production Code: PyTorch Patch Embedding Module for Vision Transformers

```python
import torch
import torch.nn as nn

class ProductionPatchEmbedding(nn.Module):
    """
    Slices 2D images into 1D token sequences using a 2D Convolution with stride = patch_size.
    """
    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2 # (224 // 16)^2 = 196
        
        # 2D Conv with kernel_size=patch_size and stride=patch_size achieves exact patch projection
        self.proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [Batch, 3, 224, 224]
        batch_size = x.shape[0]
        
        # 1. Project patches: [Batch, embed_dim, 14, 14] -> flatten to [Batch, embed_dim, 196]
        patches = self.proj(x).flatten(2).transpose(1, 2) # [Batch, 196, embed_dim]
        
        # 2. Prepend [CLS] token and add learned 1D positional embeddings
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, patches), dim=1) # [Batch, 197, embed_dim]
        x = x + self.pos_embed
        return x

# Verification
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    patch_embed = ProductionPatchEmbedding().to(device)
    dummy_image = torch.randn(2, 3, 224, 224, device=device)
    token_sequence = patch_embed(dummy_image)
    print(f"ViT Output Token Sequence Shape: {token_sequence.shape} (Ready for Standard Transformer)")
```

---

## 🚨 Layer 5: Edge Cases, Failure Modes & Staff-Level War Stories

- **Low-Resolution OCR Degradation in Dense Documents**:
  - *Symptom*: Vision model hallucinates numbers when reading small font in a $1080\text{p}$ receipt or financial invoice.
  - *Root Cause*: Resizing a $1920\times 1080$ image to $224\times 224$ blurs 8pt fonts into unreadable pixel blobs.
  - *Staff-Level Fix*: Enforce **AnyRes High-Resolution Tiling** (e.g. LLaVA-NeXT / Qwen2-VL) or crop document regions into $448\times 448$ sub-tiles.
- **Visual Token Bloat in Multi-Image Contexts**:
  - *Symptom*: Ingesting 10 video frames creates $10 \times 980 = 9,800$ tokens, filling context and slowing inference.
  - *Staff-Level Fix*: Apply a **Spatial Pooling Convolution ($2\times 2$ stride 2)** to compress 4 visual tokens into 1 token ($75\%\text{ token reduction}$) before feeding into the LLM decoder.
