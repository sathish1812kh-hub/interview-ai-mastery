# The All-in-One Master AI, LLM & Software Engineering Interview Bible

> **The Ultimate Executive Reference Guide for Technical Interviews & Production Architecture**  
> Covering every core concept across 9 fundamental domains structured strictly by:  
> **[ What is it? ] • [ Why does it exist? ] • [ Where is it useful? ] • [ How does it work & Tools used? ]**

---

## 📑 Master Table of Contents
1. [Core Machine Learning & Deep Learning](#1-core-machine-learning--deep-learning)
   - 1.1 [Machine Learning Core & ERM](#11-machine-learning-core--empirical-risk-minimization)
   - 1.2 [Neural Networks & Perceptrons](#12-neural-networks--perceptrons)
   - 1.3 [Deep Learning & Feature Hierarchies](#13-deep-learning--feature-hierarchies)
   - 1.4 [Embeddings & Vector Spaces](#14-embeddings--semantic-vector-spaces)
2. [Transformers Deep Dive & LLM Architecture](#2-transformers-deep-dive--llm-architecture)
   - 2.1 [Transformers & Self-Attention (MHA, MQA, GQA)](#21-transformer-architecture--self-attention)
   - 2.2 [Positional Encodings & RoPE](#22-positional-encodings--rope)
   - 2.3 [Normalization, Activations & Residuals (RMSNorm, SwiGLU)](#23-normalization-activations--residuals)
   - 2.4 [Transformer Taxonomy (Encoder vs Decoder vs Seq2Seq)](#24-transformer-taxonomy-encoder-vs-decoder-vs-seq2seq)
   - 2.5 [Mixture of Experts (MoE) & Sparse Routing](#25-mixture-of-experts-moe--sparse-routing)
   - 2.6 [Efficient Attention & FlashAttention (IO Tiling)](#26-efficient-attention--flashattention)
   - 2.7 [Large Language Models (LLMs) & Alignment](#27-large-language-models-llms--alignment)
   - 2.8 [Tokens & Byte-Pair Encoding (BPE)](#28-tokens--byte-pair-encoding-bpe)
   - 2.9 [KV-Cache & PagedAttention](#29-kv-cache--pagedattention)
3. [Prompt Engineering, Structured Outputs & Context Management](#3-prompt-engineering-structured-outputs--context-management)
   - 3.1 [Generative AI Prompt Engineering](#31-generative-ai-prompt-engineering)
   - 3.2 [Structured Outputs & DSPy Compilation](#32-structured-outputs--dspy-compilation)
   - 3.3 [Context Window Management & Prompt Caching](#33-context-window-management--prompt-caching)
4. [RAG Systems & Vector Databases](#4-rag-systems--vector-databases)
   - 4.1 [Retrieval-Augmented Generation (RAG)](#41-retrieval-augmented-generation-rag)
   - 4.2 [Vector Databases & Indexing (HNSW, IVFFlat, PQ)](#42-vector-databases--indexing)
5. [Audio Intelligence & Multimodal Media Pipelines](#5-audio-intelligence--multimodal-media-pipelines)
   - 5.1 [Audio Intelligence (TTS, STT, ASR, VAD)](#51-audio-intelligence-tts-stt-asr-vad)
   - 5.2 [End-to-End Multimodal Media Pipelines](#52-end-to-end-multimodal-media-pipelines)
6. [Bots, Agents, Orchestration & Gateways](#6-bots-agents-orchestration--gateways)
   - 6.1 [Bots vs AI Agents vs RAG Agents](#61-bots-vs-ai-agents-vs-rag-agents)
   - 6.2 [Agentic AI Orchestration (LangGraph, CrewAI)](#62-agentic-ai-orchestration)
   - 6.3 [Multi-AI Model Gateways & Intelligent Routing](#63-multi-ai-model-gateways--intelligent-routing)
   - 6.4 [AI Ethics, Safety Guardrails & Governance](#64-ai-ethics-safety-guardrails--governance)
7. [AI Infrastructure, GPU Compatibility & Hardware Profiling](#7-ai-infrastructure-gpu-compatibility--hardware-profiling)
   - 7.1 [AI GPU Compatibility & VRAM Sizing](#71-ai-gpu-compatibility--vram-sizing)
   - 7.2 [Model Quantization (AWQ, GPTQ, GGUF, FP8)](#72-model-quantization)
   - 7.3 [Hardware Profiling & Telemetry](#73-hardware-profiling--telemetry)
8. [Software Testing & GenAI QA](#8-software-testing--genai-qa)
   - 8.1 [Software Testing Fundamentals & Taxonomy](#81-software-testing-fundamentals--taxonomy)
   - 8.2 [Modern Testing Tools (Playwright, Jest, CDP)](#82-modern-testing-tools)
   - 8.3 [Testing with GenAI & LLM Evaluation (Ragas, DeepEval)](#83-testing-with-genai--llm-evaluation)
9. [Agile Engineering & Issue Tracking](#9-agile-engineering--issue-tracking)
   - 9.1 [GitHub Issues, Jira & Enterprise Agile Workflows](#91-github-issues-jira--enterprise-agile-workflows)

---

# 1. Core Machine Learning & Deep Learning

---

### 1.1 Machine Learning Core & Empirical Risk Minimization

- 💡 **What is it?**
  - A paradigm of programming where systems learn a mathematical mapping function $f(X; \theta) \to y$ directly from historical data distributions instead of relying on manually written, brittle `if/else` procedural code.
- ❓ **Why does it exist?**
  - Complex real-world systems (e.g. real-time fraud detection, search ranking) involve millions of non-linear feature interactions that are mathematically impossible for human developers to hardcode into static heuristic rules.
- 🏢 **Where is it useful?**
  - **Stripe Real-Time Fraud Classifier**: Evaluates 10,000 requests/sec, predicting fraud probability in $<25\text{ms}$.
  - **Spotify Cohort Clustering**: Segmenting 500M users into acoustic micro-genres without manual genre tags.
  - **Uber Dynamic Dispatch**: Adjusting driver positioning and pricing via Reinforcement Learning policies.
- ⚙️ **How does it work & Tools used?**
  - **Empirical Risk Minimization (ERM)**: Finds parameters $\theta^*$ minimizing empirical loss plus regularization:
    $$\theta^* = \arg\min_{\theta} \frac{1}{N}\sum_{i=1}^N \mathcal{L}(y_i, f(x_i; \theta)) + \lambda \mathcal{R}(\theta)$$
  - **Loss Functions**: Binary Cross-Entropy (BCE) for 2-class classification, Categorical Cross-Entropy (CCE) for multi-class, MSE for continuous regression, and Focal Loss for extreme class imbalances ($<1\%$ fraud).
  - **Optimizers**: AdamW decouples weight decay from adaptive moment calculations ($m_t, v_t$).
  - **Tools**: `xgboost`, `lightgbm`, `scikit-learn`, `Feast` (Feature Store), `MLflow` (Experiment Registry).

---

### 1.2 Neural Networks & Perceptrons

- 💡 **What is it?**
  - A Directed Acyclic Graph (DAG) of parameterized affine matrix multiplications ($z = Wx + b$) interleaved with non-linear activation functions ($\sigma(z)$) capable of approximating any continuous mathematical function (Universal Approximation Theorem).
- ❓ **Why does it exist?**
  - Linear models (like Logistic Regression) fail completely on non-linearly separable decision boundaries (e.g. XOR logic, pixel matrices, raw audio waveforms).
- 🏢 **Where is it useful?**
  - **Industrial Defect Vision Inspection**: Real-time bounding box detection on factory assembly lines via TensorRT.
  - **Credit Card OCR**: Extracting card numbers and expiration dates from camera photos on mobile checkout SDKs.
- ⚙️ **How does it work & Tools used?**
  - **Affine Transformation & Activation**:
    $$a = \sigma(W \mathbf{x} + b)$$
  - **Modern Activations**: **GELU** ($\text{GELU}(x) = x \Phi(x)$) for Transformers; **SwiGLU** for LLaMA FFNs; **ReLU** ($\max(0, x)$) for lightweight edge CNNs.
  - **Reverse-Mode Autodifferentiation (Backpropagation)**:
    Traverses the computational graph in reverse using the matrix calculus chain rule:
    $$\frac{\partial \mathcal{L}}{\partial W^{(l)}} = \delta^{(l)} (a^{(l-1)})^T, \quad \delta^{(l)} = ((W^{(l+1)})^T \delta^{(l+1)}) \odot \sigma'(z^{(l)})$$
  - **Tools**: `PyTorch 2.x`, `torchvision`, `Triton Inference Server`, `CUDA/cuDNN`.

---

### 1.3 Deep Learning & Feature Hierarchies

- 💡 **What is it?**
  - Stacking dozens or hundreds of neural network layers to automatically learn hierarchical feature representations directly from raw perceptual tensors (pixels, sound waves, tokens) without manual feature engineering.
- ❓ **Why does it exist?**
  - Traditional ML required domain experts to hand-craft feature extraction pipelines (e.g., SIFT for images, MFCC for audio). Deep learning discovers superior end-to-end representations directly from gradient feedback.
- 🏢 **Where is it useful?**
  - **Autonomous Vehicle Perception (Tesla/Waymo)**: Detecting pedestrians, drivable space, and traffic signals.
  - **Biomedical Diagnostics**: Radiographic MRI and CT scan anomaly detection.
- ⚙️ **How does it work & Tools used?**
  - **Feature Hierarchy**: Early layers learn spatial edges/gradients $\to$ Middle layers assemble geometric textures and parts $\to$ Deep layers capture abstract semantic objects.
  - **Architectural Paradigms**:
    - **CNNs**: 2D spatial weight-sharing convolutions ($O(1)$ spatial parameters).
    - **RNNs/LSTMs**: Sequential recurrence ($h_t = \tanh(W_h h_{t-1} + W_x x_t)$) — inherently serial.
    - **Transformers**: All-to-all parallel self-attention mechanisms ($O(1)$ sequential operations).
  - **Tools**: `PyTorch`, `TensorRT`, `ONNX Runtime`, `TorchScript`.

---

### 1.4 Embeddings & Semantic Vector Spaces

- 💡 **What is it?**
  - High-density mathematical vector projections ($\mathbb{R}^D$, typically 768 to 3072 dimensions) that map unstructured data (text chunks, code files, images) into a continuous geometric coordinate space where semantic similarity corresponds to geometric proximity.
- ❓ **Why does it exist?**
  - Computers cannot compute mathematical distances on raw text strings (`"Apple iPhone"` vs `"iOS Smartphone"` share 0 keywords, but represent identical concepts). Embeddings bridge human conceptual meaning to vector geometry.
- 🏢 **Where is it useful?**
  - **GitHub Code Search**: Matching semantic intent (`"parse json safely"`) against repository source code.
  - **E-Commerce Visual Recommendations**: Finding similar items based on CLIP image embeddings.
- ⚙️ **How does it work & Tools used?**
  - **Vector Distance Metrics**:
    - **Cosine Similarity**: $\cos(\theta) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2} \in [-1.0, 1.0]$ (Directional alignment).
    - **Dot Product**: $\mathbf{u} \cdot \mathbf{v} = \sum u_i v_i$ (Combines angle and magnitude).
    - **Euclidean (L2) Distance**: $d(\mathbf{u}, \mathbf{v}) = \sqrt{\sum (u_i - v_i)^2}$.
  - **Bi-Encoder Architecture**: Sentence-Transformers / BAAI BGE project independent documents into fixed-size vectors offline for ultra-fast indexing.
  - **Tools**: `sentence-transformers`, `openai/text-embedding-3-large`, `BAAI/bge-large-en-v1.5`, `open-clip-torch`.

---

# 2. Transformers Deep Dive & LLM Architecture

---

### 2.1 Transformer Architecture & Self-Attention

- 💡 **What is it?**
  - A neural network architecture based entirely on the **Self-Attention Mechanism**, acting as an in-memory differentiable soft Key-Value hashmap lookup that relates every token to every other token in parallel.
- ❓ **Why does it exist?**
  - Overcame the fundamental limitations of sequential RNNs/LSTMs: eliminated sequential training bottlenecks ($O(N)$ serial steps $\to O(1)$ parallel operations) and solved long-range catastrophic forgetting.
- 🏢 **Where is it useful?**
  - Core foundation of all state-of-the-art LLMs (**GPT-4o, Claude 3.5, LLaMA 3, Gemini, Mistral**).
- ⚙️ **How does it work & Tools used?**
  - **Scaled Dot-Product Formula**:
    $$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$$
    where $\sqrt{d_k}$ scales dot products to prevent gradient vanishing in the Softmax layer, and $M$ is the causal lower-triangular mask.
  - **Attention Variants**:
    - **MHA (Multi-Head)**: $H$ Query, $H$ Key, $H$ Value heads (High KV-Cache VRAM).
    - **MQA (Multi-Query)**: $H$ Query heads share 1 Key and 1 Value head (Minimal VRAM, slight reasoning loss).
    - **GQA (Grouped-Query - LLaMA-3 Standard)**: $H$ Query heads grouped over $G$ Key/Value heads (**75% lower KV-cache VRAM** with zero benchmark loss).
  - **Tools**: `PyTorch SDPA` (`scaled_dot_product_attention`), `flash-attn`, `transformers`.

---

### 2.2 Positional Encodings & RoPE

- 💡 **What is it?**
  - Mathematical transformations injected into token embeddings that encode sequence order, since Self-Attention is inherently permutation-invariant.
- ❓ **Why does it exist?**
  - Without positional encodings, `"user_id = auth_token"` and `"auth_token = user_id"` produce identical attention scores. Early absolute encodings (BERT/GPT-2) failed to extrapolate beyond their fixed training length.
- 🏢 **Where is it useful?**
  - Extending context windows from 8k to **128k–1 Million tokens** in modern code reasoning engines (LLaMA 3, Qwen 2.5, DeepSeek).
- ⚙️ **How does it work & Tools used?**
  - **RoPE (Rotary Position Embeddings - Su et al.)**:
    Rotates 2D embedding pairs on a complex polar coordinate plane:
    $$R_{\Theta, m} \mathbf{x} = \begin{pmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix}$$
    The attention dot product $\langle R_m \mathbf{q}, R_n \mathbf{k} \rangle$ depends strictly on the **relative token offset $(m - n)$**.
  - **Context Scaling**: YaRN and NTK-aware interpolation scale base frequencies $\theta = 500,000 \to 1,000,000$ to support ultra-long sequences without retraining from scratch.
  - **Tools**: `RoPE implementations in PyTorch`, `vLLM`, `Hugging Face Transformers`.

---

### 2.3 Normalization, Activations & Residuals

- 💡 **What is it?**
  - The internal numerical stabilization and gradient highway infrastructure allowing 120+ layer Transformers (e.g. LLaMA 3 405B) to train stably without gradient explosion or vanishing.
- ❓ **Why does it exist?**
  - Standard LayerNorm requires two slow GPU memory reduction passes (mean and variance). Post-LN architectures suffer from severe gradient instability in deep stacks.
- 🏢 **Where is it useful?**
  - High-throughput LLM pre-training across multi-thousand GPU clusters (Meta, Mistral, Google).
- ⚙️ **How does it work & Tools used?**
  - **Residual Stream Data Bus**: $x_{l+1} = x_l + F(x_l)$. Gradients flow directly through the identity addition with zero attenuation ($\frac{\partial (x + F(x))}{\partial x} = 1 + \frac{\partial F(x)}{\partial x}$).
  - **Pre-RMSNorm**: Discards mean centering, normalizing purely by Root Mean Square magnitude:
    $$y = \frac{x}{\sqrt{\frac{1}{d}\sum x_i^2 + \epsilon}} \odot \gamma \quad (\mathbf{30\%\text{ faster GPU memory IO}})$$
  - **SwiGLU Activation**: Gated non-linear projection $\text{SwiGLU}(x) = (\text{Swish}(x W_{\text{gate}}) \otimes x W_{\text{up}}) W_{\text{down}}$.
  - **Tools**: `Triton Custom Kernels`, `PyTorch 2.x`.

---

### 2.4 Transformer Taxonomy (Encoder vs Decoder vs Seq2Seq)

- 💡 **What is it?**
  - The classification of Transformer architectures into three distinct functional design paradigms based on attention masking and pre-training objectives.
- ❓ **Why does it exist?**
  - Different NLP tasks have fundamentally different computational requirements: high-speed classification requires bidirectional context, while autoregressive code generation requires causal masking.
- 🏢 **Where is it useful?**
  - **Encoder-Only (DeBERTa-v3 / BERT)**: High-speed classification, sentiment analysis, PII entity recognition (runs in $3\text{ms}$ on CPU).
  - **Decoder-Only (LLaMA 3 / GPT-4o / Claude)**: Code completion, multi-turn reasoning, general conversational intelligence.
  - **Encoder-Decoder / Seq2Seq (Whisper / T5)**: Speech-to-Text (ASR) and cross-language translation.
- ⚙️ **How does it work & Tools used?**
  - **Attention Masks**:
    - Encoder: Full bidirectional mask ($A_{ij} = 1$).
    - Decoder: Causal lower-triangular mask ($A_{ij} = 0$ for $j > i$).
    - Seq2Seq: Bidirectional in Encoder, Causal in Decoder, connected via Cross-Attention ($Q_{\text{dec}} K_{\text{enc}}^T$).
  - **Tools**: `Hugging Face Transformers`, `vLLM`, `CTranslate2`.

---

### 2.5 Mixture of Experts (MoE) & Sparse Routing

- 💡 **What is it?**
  - An architectural scaling paradigm that replaces the monolithic dense Feed-Forward Network (FFN) with a pool of $N$ specialized expert FFNs, dynamically routing each token to only the Top-$K$ experts.
- ❓ **Why does it exist?**
  - Scaling dense models beyond 70B parameters drastically increases per-token inference FLOPs, slowing generation speed and ballooning serving costs.
- 🏢 **Where is it useful?**
  - **Mixtral 8x7B / DeepSeek-V3**: Delivers 70B–671B parameter reasoning capacity at the inference speed and FLOP cost of a 13B–37B model ($3\times$ higher throughput).
- ⚙️ **How does it work & Tools used?**
  - **Sparse Gating Router**:
    $$G(x)_i = \text{Softmax}(\text{TopK}(x W_g, k)), \quad y = \sum_{i \in \text{TopK}} G(x)_i E_i(x)$$
  - **Auxiliary Load Balancing Loss ($\mathcal{L}_{\text{aux}}$)**: Prevents "Router Collapse" (where one expert receives 100% of tokens while others starve) by penalizing routing variance across experts.
  - **Tools**: `vLLM (MoE Triton Kernels)`, `Megatron-LM (Expert Parallelism)`, `DeepSpeed`.

---

### 2.6 Efficient Attention & FlashAttention

- 💡 **What is it?**
  - IO-aware hardware tiling algorithms that compute exact Self-Attention directly inside fast on-chip GPU SRAM registers, avoiding intermediate matrix reads/writes to slow off-chip GPU HBM memory.
- ❓ **Why does it exist?**
  - Standard PyTorch attention computes intermediate $S \times S$ matrices in GPU HBM, creating an $O(N^2)$ memory bandwidth bottleneck that causes massive GPU idling and CUDA OOMs on sequences $>8\text{k}$ tokens.
- 🏢 **Where is it useful?**
  - Industrial LLM serving clusters (vLLM, TensorRT-LLM) powering 128k–1M context windows.
- ⚙️ **How does it work & Tools used?**
  - **SRAM Tiling & Online Softmax**: Slices $Q, K, V$ into blocks ($B_r, B_c$), computing the Softmax denominator incrementally without ever materializing the full $S \times S$ attention matrix in HBM ($O(N)$ memory IO).
  - **FlashAttention Evolution**:
    - FA-1: Introduces SRAM Tiling and recomputation in backward pass.
    - FA-2: Warp-level parallelization reaching **73% of peak A100 TFLOPS**.
    - FA-3: Hopper H100 TMA (Tensor Memory Accelerator) FP8 asynchronous pipelining.
  - **Tools**: `flash-attn` (Tri Dao), `torch.nn.functional.scaled_dot_product_attention`.

---

### 2.7 Large Language Models (LLMs) & Alignment

- 💡 **What is it?**
  - Billion-parameter autoregressive neural networks trained on multi-trillion token datasets to model human language and code distributions, then aligned with human intent via preference optimization.
- ❓ **Why does it exist?**
  - Raw pre-trained base models simply complete internet text (often generating toxic, repetitive, or unhelpful strings). Alignment transforms them into obedient, safe, and steerable developer assistants.
- 🏢 **Where is it useful?**
  - **GitHub Copilot, Cursor IDE, ChatGPT, Claude, Enterprise Knowledge Assistants**.
- ⚙️ **How does it work & Tools used?**
  - **The 3-Stage Lifecycle**:
    1. **Pretraining**: Self-supervised Causal Language Modeling over 15T tokens ($\mathcal{L}_{\text{CLM}} = -\sum \log P(x_t \mid x_{<t})$).
    2. **Supervised Fine-Tuning (SFT)**: Fine-tuning on curated `[System, User, Assistant]` structured dialogue.
    3. **Direct Preference Optimization (DPO)**: Aligning policy $\pi_\theta$ against reference model $\pi_{\text{ref}}$ using preferred $y_w$ and rejected $y_l$ code samples without needing an unstable reinforcement learning reward model:
       $$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$
  - **Tools**: `TRL (Transformer Reinforcement Learning)`, `Axolotl`, `Unsloth`, `vLLM`.

---

### 2.8 Tokens & Byte-Pair Encoding (BPE)

- 💡 **What is it?**
  - The atomic sub-word representation units that neural networks process, constructed by the Byte-Pair Encoding (BPE) compression algorithm.
- ❓ **Why does it exist?**
  - Character-level models are too slow ($10\times$ longer sequences), while word-level dictionaries cannot handle out-of-vocabulary terms, code syntax (`camelCaseVariables`), or non-English scripts.
- 🏢 **Where is it useful?**
  - Input/output parsing for every frontier LLM (Tiktoken in GPT-4o, SentencePiece in LLaMA-3).
- ⚙️ **How does it work & Tools used?**
  - **BPE Algorithm**:
    1. Starts with a base vocabulary of 256 individual raw bytes.
    2. Counts adjacent token co-occurrences in the training corpus.
    3. Iteratively merges the most frequent pairs until target vocabulary size $V$ is reached (e.g. 128,256 tokens in LLaMA-3).
  - **Tools**: `tiktoken` (OpenAI), `tokenizers` (Hugging Face Rust backend).

---

### 2.9 KV-Cache & PagedAttention

- 💡 **What is it?**
  - An in-memory GPU VRAM buffer that persists the Key ($K$) and Value ($V$) activation tensors of previous tokens during autoregressive token generation.
- ❓ **Why does it exist?**
  - In autoregressive generation, computing token $N$ requires attending to tokens $1 \dots N-1$. Without a cache, the GPU would re-project all previous tokens from scratch on *every single keystroke*, scaling compute quadratically ($O(N^2)$).
- 🏢 **Where is it useful?**
  - Production LLM serving backends (vLLM, TensorRT-LLM, SGLang) maximizing concurrent user capacity.
- ⚙️ **How does it work & Tools used?**
  - **KV-Cache Sizing Equation (Bytes)**:
    $$\text{VRAM}_{\text{KV}} = 2 \times N_{\text{layers}} \times N_{\text{kv\_heads}} \times d_{\text{head}} \times B_{\text{precision}} \times S_{\text{context}} \times N_{\text{batch}}$$
  - **PagedAttention (vLLM Breakthrough)**: Solves internal memory fragmentation by allocating non-contiguous virtual memory pages for KV tensors in VRAM (similar to OS virtual memory paging), increasing serving throughput by **$2\times - 4\times$**.
  - **Tools**: `vLLM`, `SGLang`, `TensorRT-LLM`.

---

# 3. Prompt Engineering, Structured Outputs & Context Management

---

### 3.1 Generative AI Prompt Engineering

- 💡 **What is it?**
  - The engineering discipline of crafting structured contextual inputs, system personas, few-shot exemplars, and reasoning directives to steer LLM output distributions deterministically without altering model weights.
- ❓ **Why does it exist?**
  - LLMs are probabilistic token predictors; naive, ambiguous prompts lead to hallucinations, formatting failures, and missed business logic constraints.
- 🏢 **Where is it useful?**
  - Enterprise summarization, customer support routing, automated code review bots.
- ⚙️ **How does it work & Tools used?**
  - **Core Prompting Paradigms**:
    - **Zero-Shot**: Direct execution without examples.
    - **Few-Shot (In-Context Learning)**: Providing $K \in [3, 8]$ gold-standard `(Input, Output)` pairs to activate induction head circuits.
    - **Chain-of-Thought (CoT)**: `"Think step by step"`, allocating more autoregressive forward-pass compute before emitting final answers.
    - **ReAct (Reason + Act)**: Interleaving internal reasoning with external API tool execution.
  - **Tools**: `LangChain Core`, `LlamaIndex`, `Promptfoo` (Prompt Regression Testing).

---

### 3.2 Structured Outputs & DSPy Compilation

- 💡 **What is it?**
  - Guaranteed type-safe JSON serialization (using Context-Free Grammar logit masking) and programmatic prompt optimization (DSPy) that replaces fragile string prompting with compiled code.
- ❓ **Why does it exist?**
  - Handcrafted prompt strings break silently when models are upgraded. Naive prompting often outputs markdown backticks (` ```json `) or trailing commas that crash downstream `json.loads()` microservices.
- 🏢 **Where is it useful?**
  - **Financial Data Extraction**: Extracting SEC 10-K disclosures directly into typed SQL database schemas with 0% schema errors.
- ⚙️ **How does it work & Tools used?**
  - **Grammar-Guided Decoding**: Parses Pydantic schemas into Finite State Machines (FSMs); during token generation, sets the logits of all invalid syntax tokens to $-\infty$.
  - **DSPy (Stanford NLP)**: Compiles high-level input/output signatures into mathematically optimal prompts by running evolutionary search over your validation dataset.
  - **Tools**: `instructor`, `pydantic v2`, `dspy-ai`, `outlines`.

---

### 3.3 Context Window Management & Prompt Caching

- 💡 **What is it?**
  - The architectural management of active working context when reasoning over massive 50,000-line codebases, combining document chunking with GPU prefix caching.
- ❓ **Why does it exist?**
  - LLMs suffer from the **"Lost in the Middle"** phenomenon (attention entropy drops by up to 40% in tokens 30%–70%), and processing 100k+ tokens incurs severe Time-to-First-Token (TTFT) latency and API costs.
- 🏢 **Where is it useful?**
  - **Monorepo Code Analysis**: Querying entire GitHub repositories in IDE assistants with sub-500ms response times.
- ⚙️ **How does it work & Tools used?**
  - **Prompt Prefix Caching (Anthropic / OpenAI)**: Hashes the static 80k+ token prompt prefix with SHA-256 and caches the precomputed KV-cache in GPU VRAM, yielding **90% lower TTFT latency and 80% cost reduction**.
  - **Strategic Placement**: Instructions & Output Schema at Top (0–10%), Reference Code in Middle (10–90%), User Query at Bottom (90–100%).
  - **Tools**: Anthropic Prompt Caching API, OpenAI Context Caching, `langchain-text-splitters`.

---

# 4. RAG Systems & Vector Databases

---

### 4.1 Retrieval-Augmented Generation (RAG)

- 💡 **What is it?**
  - An architecture that grounds LLM generative responses on private, dynamic enterprise data by retrieving relevant document passages at query time and injecting them into the prompt.
- ❓ **Why does it exist?**
  - Solves the three critical flaws of foundation LLMs: **Parametric Hallucinations**, **Knowledge Cutoffs**, and **Lack of Private Enterprise Data Access**—without requiring costly continual model retraining.
- 🏢 **Where is it useful?**
  - **Enterprise Confluence / Notion Search**: Answering employee questions grounded strictly on internal company wikis with exact source citations.
- ⚙️ **How does it work & Tools used?**
  - **Production Two-Stage Hybrid Retrieval Pipeline**:
    1. **Stage 1 (Hybrid Recall)**: Executes Dense Vector Search (Bi-Encoder embeddings) AND Sparse Keyword Search (BM25) simultaneously.
    2. **Fusion**: Merges candidate lists using **Reciprocal Rank Fusion (RRF)**:
       $$\text{RRF}(d) = \sum_{m \in \{\text{dense}, \text{sparse}\}} \frac{1}{60 + r_m(d)}$$
    3. **Stage 2 (Cross-Encoder Reranking)**: Scores the Top-50 candidates with a full Cross-Encoder (Cohere Rerank) and sends only the Top-5 purest chunks to the LLM.
  - **Tools**: `LlamaIndex`, `LangChain`, `Cohere Rerank API`, `Ragas` (Evaluation).

---

### 4.2 Vector Databases & Indexing (HNSW, IVFFlat, PQ)

- 💡 **What is it?**
  - Specialized database storage engines optimized for Approximate Nearest Neighbor (ANN) vector search across 100M+ high-dimensional embeddings in $<10\text{ms}$.
- ❓ **Why does it exist?**
  - Brute-force exact k-NN search requires scanning every vector sequentially ($O(N \cdot d)$), which takes seconds/minutes on large datasets. Vector databases build spatial graph and cluster indices for logarithmic ($O(\log N)$) retrieval.
- 🏢 **Where is it useful?**
  - **Shopify / Amazon 50M Catalog Search**: Finding product recommendations filtered by `merchant_id` and `price <= 200`.
- ⚙️ **How does it work & Tools used?**
  - **Indexing Algorithms**:
    - **IVFFlat**: Partitions vector space into Voronoi cells via k-means clustering; searches only the $n_{\text{probe}}$ nearest centroids.
    - **HNSW (Hierarchical Navigable Small World)**: Multi-layer geometric skip-list graph. Higher layers make giant leaps across clusters; bottom layer connects nearest neighbors.
    - **Product Quantization (PQ)**: Compresses 1536-dim FP32 vectors ($6,144\text{ bytes}$) down to 96 bytes ($98.4\%\text{ compression}$).
  - **Single-Stage Filtered HNSW**: Applies metadata bitmasks during graph traversal rather than naive post-filtering (which collapses recall).
  - **Tools**: `Qdrant` (Rust backend, single-stage filtering), `pgvector`, `Milvus`, `Pinecone`.

---

# 5. Audio Intelligence & Multimodal Media Pipelines

---

### 5.1 Audio Intelligence (TTS, STT, ASR, VAD)

- 💡 **What is it?**
  - The end-to-end voice intelligence stack combining Voice Activity Detection (VAD), Automatic Speech Recognition (ASR / STT), Speaker Diarization, and Neural Text-to-Speech (TTS).
- ❓ **Why does it exist?**
  - Enables humans to interact with AI agents naturally via low-latency, full-duplex conversational voice without keyboards or screens.
- 🏢 **Where is it useful?**
  - **Zoom Live Meeting Transcription**: Real-time multi-speaker transcription and automated meeting notes.
  - **Twilio Real-Time Voice Support Bots**: Sub-300ms phone support agents with natural barge-in handling.
- ⚙️ **How does it work & Tools used?**
  - **Signal Processing**: 16kHz PCM audio sliced via Short-Time Fourier Transform (STFT) into 80-channel Log-Mel Spectrograms.
  - **VAD & ASR**: **Silero VAD** strips background silence; **OpenAI Whisper / Deepgram Nova-2** transcribes speech autoregressively.
  - **TTS & Vocoders**: **Cartesia / ElevenLabs** stream phoneme audio; **HiFi-GAN** neural vocoders synthesize 44.1kHz speech.
  - **Full-Duplex Barge-In**: When user speaks during assistant playback, local VAD detects energy, instantly flushes browser playback buffers, and aborts the in-flight LLM stream in $<50\text{ms}$.
  - **Tools**: `faster-whisper`, `silero-vad`, `pyannote.audio`, `LiveKit WebRTC`, `ElevenLabs`.

---

### 5.2 End-to-End Multimodal Media Pipelines

- 💡 **What is it?**
  - High-throughput distributed pipelines that ingest, hardware-demux, extract keyframes, transcribe audio, and embed video/image streams for unified multimodal AI search and moderation.
- ❓ **Why does it exist?**
  - Video files are massive binary containers (MP4, MKV) combining multiplexed video and audio streams that foundation text LLMs cannot parse natively.
- 🏢 **Where is it useful?**
  - **YouTube / TikTok Automated Content Moderation**: Ingesting 10,000 videos/hour for policy compliance and visual search indexing.
- ⚙️ **How does it work & Tools used?**
  - **Hardware Demuxing**: Uses **FFmpeg with NVDEC GPU acceleration** to split MP4 into 16kHz PCM audio and raw RGB video frames.
  - **Scene Change Cut Detection**: Slices keyframes only when pixel delta score exceeds threshold ($\frac{1}{HW}\sum |I_t - I_{t-1}| > 0.35$), cutting redundant frames by 80%.
  - **Cross-Modal Alignment**: **SigLIP / CLIP** embeds text and video keyframes into a shared vector space via InfoNCE loss, enabling cross-modal text-to-video search.
  - **Tools**: `FFmpeg (NVENC/NVDEC)`, `Decord` (GPU-Direct Video Loader), `open-clip-torch`, `Qdrant`.

---

# 6. Bots, Agents, Orchestration & Gateways

---

### 6.1 Bots vs AI Agents vs RAG Agents

- 💡 **What is it?**
  - The evolution of automated conversational software across the autonomy spectrum:
    $$\text{Rule-Based Bot} \longrightarrow \text{Generative Bot} \longrightarrow \text{RAG Agent} \longrightarrow \text{Autonomous AI Agent}$$
- ❓ **Why does it exist?**
  - Rule-based bots derail on unexpected inputs; RAG systems can only answer questions passively. Autonomous agents perceive their environment, create multi-step plans, execute tools (APIs, SQL, Shell), and self-correct on errors.
- 🏢 **Where is it useful?**
  - **Datadog / K8s Autonomous SRE Agent**: Receives high-memory alert $\to$ pulls metrics $\to$ restarts deployment via `kubectl` $\to$ files Jira ticket.
- ⚙️ **How does it work & Tools used?**
  - **Core Subsystems of an Autonomous Agent**:
    1. **Brain**: LLM Reasoning & Planning Policy.
    2. **Memory**: Working Memory (context window), Episodic Memory (past trajectories in vector DB), Semantic Memory (domain facts).
    3. **Planning & Reflexion**: Decomposing goals into DAGs and generating self-critique traces upon tool failure.
    4. **Tool Actuators**: Structured JSON schema interfaces executing real-world REST APIs, Python REPLs, and Bash scripts.
  - **Tools**: `LangGraph`, `CrewAI`, `AutoGen`, `Redis`, `LangSmith`.

---

### 6.2 Agentic AI Orchestration

- 💡 **What is it?**
  - Frameworks and state machine engines that coordinate multi-agent squads, managing state persistence, cycles, and human-in-the-loop approvals.
- ❓ **Why does it exist?**
  - Asking a single prompt to solve a 20-step enterprise software engineering task leads to compounding errors and context clutter. Multi-agent squads divide responsibilities cleanly.
- 🏢 **Where is it useful?**
  - **Automated DevOps Squad**: Repo Scraper $\to$ Coder Agent $\to$ PyTest Critic Agent $\to$ PR Approver.
- ⚙️ **How does it work & Tools used?**
  - **Orchestration Topologies**:
    - **Sequential Pipeline**: Linear execution ($A \to B \to C$).
    - **Supervisor-Worker**: Router delegates sub-tasks to specialized domain sub-agents.
    - **Evaluator-Optimizer (Reflection)**: Coder $\leftrightarrow$ Critic quality gate loop.
    - **Swarm**: Dynamic peer-to-peer handoffs (`transfer_to_billing()`).
  - **LangGraph StateGraphs**: Compiles nodes, state reducers, and conditional edges into a persistent cyclic state machine with database checkpointers.
  - **Tools**: `langgraph`, `crewai`, `autogen`, `langgraph-checkpoint-postgres`.

---

### 6.3 Multi-AI Model Gateways & Intelligent Routing

- 💡 **What is it?**
  - An enterprise reverse-proxy and air-traffic-control gateway that automatically routes prompts to the fastest, cheapest model and manages circuit breakers across providers.
- ❓ **Why does it exist?**
  - Sending simple classification tasks to GPT-4o wastes money ($15/1M tokens). Direct provider integration creates vendor lock-in and leaves apps vulnerable to provider outages and rate limits (HTTP 429).
- 🏢 **Where is it useful?**
  - Enterprise SaaS gateways serving 10M requests/day with **85% cost reduction and 99.99% uptime**.
- ⚙️ **How does it work & Tools used?**
  - **Model Cascading**: Routes 80% simple queries to Tier-1 models (LLaMA-3-8B / Claude Haiku @ $0.20/1M tokens) and 20% complex reasoning to Tier-2 models (Claude Sonnet / GPT-4o @ $15/1M tokens).
  - **Semantic Routing**: Evaluates query embeddings against route clusters in $<5\text{ms}$ on CPU.
  - **Resilience Engine**: Circuit Breaker Finite State Machine (Closed $\to$ Open $\to$ Half-Open) with Exponential Backoff and Full Jitter failover.
  - **Tools**: `LiteLLM Proxy`, `Portkey`, `semantic-router`, `pybreaker`.

---

### 6.4 AI Ethics, Safety Guardrails & Governance

- 💡 **What is it?**
  - Real-time inbound and outbound verification layers that protect generative AI systems from prompt injections, PII leaks, toxicity, and hallucinations.
- ❓ **Why does it exist?**
  - Foundation models can be jailbroken by adversarial users, leak private customer data (SSNs/API keys), or generate fatal medical/financial hallucinations that create massive regulatory liability (HIPAA, GDPR, EU AI Act).
- 🏢 **Where is it useful?**
  - **HIPAA-Compliant Healthcare Assistants**: Automatically masking patient names and verifying drug dosages before rendering clinical notes.
- ⚙️ **How does it work & Tools used?**
  - **Inbound Security**: **Microsoft Presidio** detects and tokenizes PII via NER/Regex; **Meta Llama Guard 3** classifies prompts across 13 core hazard categories.
  - **Outbound Verification**: Natural Language Inference (NLI) scores entailment between retrieved documents and generated claims to block hallucinations.
  - **Tools**: `presidio-analyzer`, `llama-guard-3`, `nemo-guardrails`, `Cleanlab`.

---

# 7. AI Infrastructure, GPU Compatibility & Hardware Profiling

---

### 7.1 AI GPU Compatibility & VRAM Sizing

- 💡 **What is it?**
  - The hardware architecture, memory bandwidth constraints, and sizing formulas required to deploy LLMs on NVIDIA GPUs (A100, H100, RTX 4090).
- ❓ **Why does it exist?**
  - If required VRAM exceeds physical GPU memory by even 1 megabyte, PyTorch throws a fatal `CUDA Out of Memory` crash.
- 🏢 **Where is it useful?**
  - Sizing self-hosted GPU clusters for high-throughput enterprise LLM serving.
- ⚙️ **How does it work & Tools used?**
  - **Total VRAM Sizing Equation**:
    $$\text{VRAM}_{\text{total}} = \underbrace{P \times B \times 1.15}_{\text{Weights}} + \underbrace{2 \cdot L \cdot H \cdot D \cdot B \cdot S \cdot N}_{\text{KV-Cache}} + \underbrace{\text{Activations} + 2\text{GB}}_{\text{CUDA Runtime Overhead}}$$
  - **Distributed Parallelism**:
    - **Tensor Parallelism (TP)**: Shards weight matrices within a node across ultra-fast **NVLink** (900 GB/s).
    - **Pipeline Parallelism (PP)**: Shards Transformer layers across distinct nodes over InfiniBand.
  - **Tools**: `vLLM`, `TensorRT-LLM`, `PyTorch FSDP`, `Megatron-LM`.

---

### 7.2 Model Quantization (AWQ, GPTQ, GGUF, FP8)

- 💡 **What is it?**
  - Compressing high-precision floating-point model weights (FP16/BF16 = 2 bytes) down to low-bit integers (INT8 = 1 byte, INT4 = 0.5 byte) with minimal loss in perplexity.
- ❓ **Why does it exist?**
  - A 70B parameter model in FP16 requires 140GB VRAM (needing two $15,000 A100 GPUs). In 4-bit AWQ, it shrinks to **35GB**, fitting on a single GPU.
- 🏢 **Where is it useful?**
  - Deploying 70B models on cost-effective enterprise GPUs or running local models on laptops.
- ⚙️ **How does it work & Tools used?**
  - **Quantization Taxonomy**:
    - **AWQ (Activation-aware)**: Protects the top 1% salient activation outlier channels in FP16, quantizing the rest to 4-bit (Near zero perplexity loss).
    - **GPTQ**: Second-order Hessian optimization for GPU batch serving.
    - **GGUF (llama.cpp)**: CPU and Apple Silicon unified memory format.
    - **FP8 (E4M3)**: Native 8-bit floating point on NVIDIA Hopper H100 and Blackwell B200.
  - **Tools**: `autoawq`, `bitsandbytes`, `llama.cpp`, `exllamav2`.

---

### 7.3 Hardware Profiling & Telemetry

- 💡 **What is it?**
  - Real-time diagnostic monitoring and profiling of GPU memory bandwidth, compute utilization, temperatures, and kernel execution times.
- ❓ **Why does it exist?**
  - Single-user LLM generation is **Memory-Bandwidth Bound** (Arithmetic Intensity $<1\text{ FLOP/byte}$), meaning adding more Tensor Cores fails to speed up generation without continuous batching.
- 🏢 **Where is it useful?**
  - Eliminating tail latency bottlenecks and memory fragmentation in production clusters.
- ⚙️ **How does it work & Tools used?**
  - **Roofline Model**: Identifies whether a model is Memory-Bound vs Compute-Bound.
  - **Memory Fragmentation Fix**: Setting `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` or deploying vLLM PagedAttention.
  - **Tools**: `nvidia-smi`, `PyTorch Profiler`, `Nsight Systems`, `nvtop`, `Prometheus DCGM Exporter`.

---

# 8. Software Testing & GenAI QA

---

### 8.1 Software Testing Fundamentals & Taxonomy

- 💡 **What is it?**
  - The systematic engineering discipline of verifying software quality across 8 distinct scopes (Unit, Integration, E2E, Regression, Smoke, Sanity, UAT, Chaos) before production deployment.
- ❓ **Why does it exist?**
  - Untested code leads to catastrophic production outages, security vulnerabilities, and revenue losses.
- 🏢 **Where is it useful?**
  - **Stripe Payment Gateway Test Suite**: Unit testing currency math $\to$ Integration testing PostgreSQL transactions $\to$ E2E testing browser checkout.
- ⚙️ **How does it work & Tools used?**
  - **The Testing Pyramid**: Broad base of fast Unit Tests ($<5\text{ms}$) $\to$ Middle tier of Integration Tests (Testcontainers) $\to$ Narrow apex of E2E UI Tests (Playwright).
  - **The 5 Test Doubles (Gerard Meszaros)**: Dummy, Stub (canned data), Spy (call recorder), Mock (pre-programmed expectations), Fake (working in-memory SQLite/Dict implementation).
  - **Performance Metrics**: Throughput (RPS), p50/p95/p99 latency percentiles, error rate SLAs ($<0.01\%$).
  - **Tools**: `pytest`, `jest`, `vitest`, `Testcontainers`, `k6`, `Locust`.

---

### 8.2 Modern Testing Tools (Playwright, Jest, CDP)

- 💡 **What is it?**
  - The modern developer toolkit for browser automation, DOM inspection, network mocking, and parallel test execution.
- ❓ **Why does it exist?**
  - Legacy tools (Selenium) suffered from fragile CSS selectors, flaky execution, and slow HTTP JSONWire protocols. Modern tools use persistent WebSocket protocols with built-in auto-waiting.
- 🏢 **Where is it useful?**
  - Continuous cross-browser testing across Chromium, Firefox, and WebKit in CI/CD pipelines.
- ⚙️ **How does it work & Tools used?**
  - **Chrome DevTools Protocol (CDP)**: Direct binary WebSocket debugging interface to Chromium's V8 engine.
  - **Playwright 5 Actionability Checks**: Automatically asserts that DOM elements are *Attached, Visible, Stable, Receives Events, and Enabled* before firing clicks, eliminating flaky `sleep()` calls.
  - **Browser Contexts**: Isolated browser sessions created in $<10\text{ms}$ with zero state leakage.
  - **Tools**: `@playwright/test`, `puppeteer`, `jest`, `msw` (Mock Service Worker).

---

### 8.3 Testing with GenAI & LLM Evaluation (Ragas, DeepEval)

- 💡 **What is it?**
  - Using GenAI (Claude, GPT-4o, Qwen) to synthesize thousands of edge-case test suites, and deploying quantitative LLM evaluation frameworks (LLM-as-a-Judge) in CI/CD.
- ❓ **Why does it exist?**
  - Traditional string assertions (`assert output == "expected"`) fail completely on non-deterministic generative AI outputs. LLM evaluations provide objective, mathematical quality scoring.
- 🏢 **Where is it useful?**
  - **Continuous Prompt Regression Gate in GitHub Actions**: Grading RAG answer faithfulness on 200 golden test cases before allowing PR merges.
- ⚙️ **How does it work & Tools used?**
  - **The Ragas Triad Mathematical Metrics**:
    - **Faithfulness**: Fraction of generated claims entailed by retrieved context:
      $$\text{Faithfulness} = \frac{|\text{Entailed Claims}|}{|\text{Total Generated Claims}|} \in [0.0, 1.0]$$
    - **Answer Relevance**: Semantic cosine similarity between user query and generated answer.
    - **Context Precision**: Signal-to-noise ranking of retrieved passages.
  - **LLM-as-a-Judge De-Biasing**: Mitigating Position Bias, Verbosity Bias, and Self-Preference Bias through position permutation and Chain-of-Thought scoring rubrics.
  - **Tools**: `deepeval`, `ragas`, `promptfoo`, `giskard`.

---

# 9. Agile Engineering & Issue Tracking

---

### 9.1 GitHub Issues, Jira & Enterprise Agile Workflows

- 💡 **What is it?**
  - The organizational operating system that connects business requirements to Git pull requests, automated CI/CD testing, and incident response protocols.
- ❓ **Why does it exist?**
  - Engineering teams without structured tracking suffer from untracked production defects, long-lived merge conflicts, missed deadlines, and failed SOC2 compliance audits.
- 🏢 **Where is it useful?**
  - Coordinating 200+ software engineers delivering continuous, zero-downtime microservice deployments.
- ⚙️ **How does it work & Tools used?**
  - **Hierarchy of Work**: Epic $\to$ User Story $\to$ Engineering Task $\to$ Bug Ticket.
  - **Trunk-Based Development**: Short-lived feature branches ($<48\text{ hours}$) squash-merged into `main`, hiding incomplete features behind **Feature Flags** (LaunchDarkly).
  - **Smart Commits**: Cryptographically links Git commits to tickets (`git commit -m "PROJ-102: Add JWT refresh token #resolve"`).
  - **Sev-1 Incident Protocol**: Sentry HTTP 500 spike $\to$ Jira ticket $\to$ PagerDuty on-call page $\to$ Hotfix branch $\to$ GitHub PR $\to$ Canary deploy $\to$ 5-Whys Root Cause Analysis (RCA).
  - **Tools**: `GitHub CLI (gh)`, `Jira Software`, `LaunchDarkly`, `PagerDuty`, `ArgoCD`.

---

## 🎯 Executive Interview Summary Matrix

| Concept | What is it? (1-Line Summary) | Core Production Tool / Library |
| :--- | :--- | :--- |
| **Machine Learning** | Function approximation learning optimal weights from data | `xgboost`, `scikit-learn`, `Feast` |
| **Neural Networks** | DAG of affine matrix transforms with non-linear activations | `PyTorch 2.x`, `CUDA`, `cuDNN` |
| **Embeddings** | Dense vector projections mapping semantic meaning to geometry | `sentence-transformers`, `BGE` |
| **Transformers** | In-memory soft Key-Value attention hashmap architecture | `flash-attn`, `PyTorch SDPA` |
| **RoPE** | Complex 2D phase rotations preserving relative token offsets | `vLLM`, `transformers` |
| **RMSNorm** | Fast layer normalization without mean reduction | `Triton Kernels`, `PyTorch` |
| **MoE** | Sparse router dispatching tokens to Top-K expert workers | `vLLM MoE`, `DeepSeek-V3` |
| **FlashAttention** | On-chip GPU SRAM IO tiling eliminating HBM bottlenecks | `flash-attn` (Tri Dao) |
| **LLMs & Alignment** | Autoregressive token predictors aligned via SFT & DPO | `TRL`, `Axolotl`, `vLLM` |
| **Tokens & BPE** | Sub-word byte compression vocabulary representations | `tiktoken`, `tokenizers` |
| **KV-Cache** | GPU VRAM buffer persisting previous token activations | `vLLM PagedAttention` |
| **Prompt Engineering** | Structuring inputs & few-shot induction head triggers | `LangChain Core`, `DSPy` |
| **Structured Outputs** | Grammar-guided CFG logit masking for guaranteed JSON | `instructor`, `pydantic v2` |
| **Prompt Caching** | SHA-256 prefix hashing reusing KV-cache in GPU VRAM | `Anthropic Prompt Caching` |
| **RAG Systems** | Grounding LLM answers via hybrid retrieval & reranking | `LlamaIndex`, `Cohere Rerank` |
| **Vector Databases** | Sub-10ms logarithmic Approximate Nearest Neighbor search | `Qdrant`, `pgvector`, `Milvus` |
| **Audio Intelligence** | Full-duplex conversational voice with Silero VAD & barge-in | `faster-whisper`, `LiveKit` |
| **Media Pipelines** | Hardware demuxing, scene detection & CLIP search | `FFmpeg NVDEC`, `Decord` |
| **Autonomous Agents** | Goal-directed systems that plan, execute tools & self-correct | `LangGraph`, `CrewAI` |
| **Agent Orchestration** | Cyclic state machines with checkpointers & reducers | `LangGraph StateGraph` |
| **Multi-Model Gateways**| Dynamic semantic routing & circuit breaker failovers | `LiteLLM Proxy`, `Portkey` |
| **AI Safety Guardrails** | PII redaction (Presidio) & hazard filtering (Llama Guard) | `Microsoft Presidio`, `Llama Guard 3` |
| **GPU Sizing & VRAM** | Calculating model weights, KV-cache, and parallelism | `nvidia-smi`, `PyTorch Profiler` |
| **Model Quantization** | Compressing FP16 weights to INT4 with outlier preservation | `AWQ`, `GGUF`, `bitsandbytes` |
| **Software Testing** | Testing pyramid from unit to ephemeral DB integration | `pytest`, `Testcontainers`, `Playwright` |
| **Modern Test Tools** | Direct Chrome DevTools Protocol & auto-waiting automation | `@playwright/test`, `Jest`, `CDP` |
| **GenAI QA & Evals** | Quantitative LLM-as-a-judge scoring of faithfulness | `deepeval`, `ragas`, `promptfoo` |
| **Agile & Git Release** | Trunk-based development & Sev-1 incident escalation | `GitHub CLI`, `Jira`, `PagerDuty` |

---
*Created as part of the [AI, LLMs & Transformers Master Knowledge Base](README.md).*
