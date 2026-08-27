# 🎓 The 5-Layer Deep AI, LLM & Software Engineering Master Curriculum

> An exhaustive, production-grade, and pedagogically mastercrafted reference guide designed for modern Full-Stack AI Engineers, System Architects, and Software Engineering Leaders.

---

> [!TIP]
> ### ⚡ Looking for a Single Master Document?
> Read **[The All-in-One Master Interview Bible (`ALL_IN_ONE_MASTER_INTERVIEW_BIBLE.md`)](./ALL_IN_ONE_MASTER_INTERVIEW_BIBLE.md)** — All 25+ concepts structured strictly by **What? Why? Where? How & Tools?** in a single high-density cheat sheet.

---

---

## 🏛️ The 5 Pedagogical Layers of Mastery

Every single guide in this repository is strictly structured across **5 layers of depth** to guarantee intuitive retention, architectural mastery, and staff-level interview readiness:

```
┌────────────────────────────────────────────────────────────────────────┐
│  Layer 1: The Intuition & Mental Model (ELI5 / Concrete Analogy)       │
├────────────────────────────────────────────────────────────────────────┤
│  Layer 2: Core Architecture & Under-the-Hood Mechanics (Math & Flows)   │
├────────────────────────────────────────────────────────────────────────┤
│  Layer 3: Real-Time Production Use Case & System Architecture (Mermaid) │
├────────────────────────────────────────────────────────────────────────┤
│  Layer 4: Production Tech Stack, Tooling Ecosystem & Practical Code   │
├────────────────────────────────────────────────────────────────────────┤
│  Layer 5: Edge Cases, Failure Modes & Staff-Level War Stories          │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 🗺️ Master Curriculum Navigation & Table of Contents

### [Module 1: Core Machine Learning & Deep Learning Foundations](./01_core_ml_dl_foundations/)
- **[01. Machine Learning Core Foundations](./01_core_ml_dl_foundations/01_machine_learning_core.md)**
  *Supervised vs Unsupervised vs RL, Loss Functions (MSE, Cross-Entropy), Gradient Descent & Adam, Bias-Variance Tradeoff, L1/L2 Regularization, Fraud Detection Pipeline.*
- **[02. Neural Networks & Deep Learning Foundations](./01_core_ml_dl_foundations/02_neural_networks_and_deep_learning.md)**
  *Perceptrons, Forward/Backprop Calculus, Activation Functions (GELU, Swish, ReLU), CNNs vs RNNs vs Self-Attention ($Q, K, V$), Autonomous Driving Vision Pipeline.*

---

### [Module 2: LLM Internals, Prompt Engineering & Context Management](./02_llm_internals_and_prompting/)
- **[03. LLM Architecture, Tokenization & KV-Cache Internals](./02_llm_internals_and_prompting/03_llm_architecture_and_tokens.md)**
  *Byte-Pair Encoding (BPE), Decoder-Only Transformer Stack, Pretraining, SFT, RLHF & DPO, KV-Cache Mathematics, vLLM Streaming Server.*
- **[04. Generative AI Prompt Engineering & Advanced Optimization (DSPy)](./02_llm_internals_and_prompting/04_genai_prompt_engineering.md)**
  *Zero/Few-Shot In-Context Learning, Chain-of-Thought (CoT), Tree-of-Thoughts (ToT), ReAct Loop, Pydantic Structured Outputs, DSPy Teleprompter, Injection Defense.*
- **[05. Context Window Management, Long Context & Token Optimization](./02_llm_internals_and_prompting/05_context_window_management.md)**
  *Token Limits, Semantic Chunking, "Lost in the Middle" Attention Phenomenon, Needle-in-a-Haystack (NIAH), Anthropic/OpenAI Prompt Caching.*

---

### [Module 3: RAG & Vector Databases](./03_rag_and_vector_databases/)
- **[06. RAG Systems, Embeddings & Advanced Search](./03_rag_and_vector_databases/06_rag_systems_and_embeddings.md)**
  *Dense vs Sparse BM25 Embeddings, Two-Stage Retrieval, HyDE, Cohere/BGE Cross-Encoder Reranking, RAG Triad Evaluation (Faithfulness, Relevance).*
- **[07. Vector Databases, Indexing Algorithms & Storage Engines](./03_rag_and_vector_databases/07_vector_databases_and_indexing.md)**
  *HNSW Graph Layers, IVFFlat, Product Quantization (PQ), Qdrant Payload Single-Stage Filtering, pgvector PostgreSQL Extensions, Recall Collapse Pitfalls.*

---

### [Module 4: Media Pipelines & Audio Intelligence](./04_media_pipelines_and_audio_intelligence/)
- **[08. Audio Intelligence: Speech-to-Text, Text-to-Speech & Real-Time Voice](./04_media_pipelines_and_audio_intelligence/08_audio_intelligence_tts_stt_asr.md)**
  *Whisper ASR, Silero Voice Activity Detection (VAD), PyAnnote Speaker Diarization, ElevenLabs/Cartesia TTS, Full-Duplex WebSockets & Interruption Handling.*
- **[09. End-to-End Multimodal Media Pipelines: Video, Audio, Vision & Streaming](./04_media_pipelines_and_audio_intelligence/09_end_to_end_multimodal_media_pipeline.md)**
  *FFmpeg Hardware Demuxing, Scene-Change Keyframe Detection, Audio-Video Track Sync, Vision LLMs (GPT-4o, Claude 3.5, Gemini Pro), Multimodal Vector Search.*

---

### [Module 5: Agentic AI, Multi-Model Orchestration & Governance](./05_agentic_ai_and_multi_model_orchestration/)
- **[10. Bots vs AI Agents vs RAG Agents: Architecture & Evolution](./05_agentic_ai_and_multi_model_orchestration/10_bots_vs_agents_vs_rag_agents.md)**
  *Taxonomy Spectrum: Rule Bots vs Generative Bots vs RAG vs Autonomous Tool Agents, ReAct Execution Loops, Memory Layers, Autonomous SRE Triage.*
- **[11. Agentic AI Orchestration: LangGraph, CrewAI, AutoGen & Multi-Agent Swarms](./05_agentic_ai_and_multi_model_orchestration/11_agentic_ai_orchestration.md)**
  *Supervisor-Worker Patterns, Sequential Chains, LangGraph StateGraphs, Reducer Functions, Checkpointing & Time-Travel Debugging, Deadlock Prevention.*
- **[12. Multi-AI Model Orchestration, AI Gateways & Intelligent Routing](./05_agentic_ai_and_multi_model_orchestration/12_multi_ai_model_orchestration_gateway.md)**
  *LiteLLM Proxy, Semantic Router, Model Cascading (Small -> Large), Circuit Breakers, Rate Limit (429) Thundering Herd Mitigation, Semantic Caching.*
- **[13. AI Ethics, Safety Guardrails & Enterprise Governance](./05_agentic_ai_and_multi_model_orchestration/13_ai_ethics_guardrails_governance.md)**
  *Input/Output Guardrails, Microsoft Presidio PII Masking, Llama Guard 3, NVIDIA NeMo Guardrails, HIPAA Compliance, Hallucination Entailment Verification.*

---

### [Module 6: AI Infrastructure, GPU Compatibility & Hardware Profiling](./06_ai_infrastructure_and_hardware_profiling/)
- **[14. AI GPU Compatibility, Infrastructure & Hardware Profiling](./06_ai_infrastructure_and_hardware_profiling/14_gpu_compatibility_and_hardware_profiling.md)**
  *NVIDIA SM / Tensor Cores / HBM Memory, VRAM Sizing Formulas, AWQ/GPTQ/GGUF Quantization, vLLM Tensor Parallelism, `nvidia-smi` & PyTorch Profiler.*

---

### [Module 7: Software Testing, Automation & GenAI-Driven QA](./07_software_testing_and_genai_qa/)
- **[15. Software Testing Fundamentals: Unit, Integration, E2E, UAT & Performance](./07_software_testing_and_genai_qa/15_testing_types_and_fundamentals.md)**
  *The Testing Pyramid, Unit vs Integration vs E2E vs Regression vs Smoke/Sanity, Test Doubles (Mocks, Stubs, Spies, Fakes), PyTest, Locust Load Testing.*
- **[16. Modern Testing Tools: Chrome DevTools, Playwright, Jest & Puppeteer](./07_software_testing_and_genai_qa/16_modern_testing_tools.md)**
  *Chrome DevTools Protocol (CDP), Playwright WebSocket Engine, Auto-Waiting, Network Interception, JSDOM Jest Runners, Trace Viewers.*
- **[17. Testing with GenAI, Synthetic QA & LLM Evaluation Frameworks](./07_software_testing_and_genai_qa/17_testing_with_genai_and_llm_evals.md)**
  *Test Generation with Claude/ChatGPT/Qwen, Synthetic Fuzzing Data, Ragas & DeepEval (Faithfulness, Relevance), LLM-as-a-Judge De-Biasing, Promptfoo CI/CD.*

---

### [Module 8: Software Engineering Workflow & Issue Tracking](./08_software_engineering_workflow/)
- **[18. GitHub Issues, Jira & Enterprise Agile Engineering Workflows](./08_software_engineering_workflow/18_github_issues_jira_and_agile_workflows.md)**
  *Agile Scrum Sprints, Epics vs Stories vs Tasks vs Bugs, GitHub Issues vs Jira Software, Trunk-Based Development, PR Templates, Sev-1 Hotfix Lifecycles.*

---

### [Module 9: Transformers Deep Dive & Advanced Architectures](./09_transformers_deep_dive/)
- **[01. Transformer Architecture, Scaled Dot-Product & Attention Mechanisms (MHA, MQA, GQA)](./09_transformers_deep_dive/01_transformer_architecture_and_self_attention.md)**
  *Mathematical derivations of $\frac{QK^T}{\sqrt{d_k}}V$, Multi-Head vs Multi-Query vs Grouped-Query Attention (GQA), Cross-Attention Seq2Seq translation engine.*
- **[02. Positional Encodings, RoPE & Context Scaling](./09_transformers_deep_dive/02_positional_encodings_rope_and_embeddings.md)**
  *Sinusoidal vs Learned vs Relative vs RoPE (Rotary Position Embeddings), Complex 2D rotations, YaRN & NTK-aware 128k context extrapolation.*
- **[03. Normalization, Activations & Residual Streams (RMSNorm, SwiGLU, Pre-LN)](./09_transformers_deep_dive/03_normalization_activations_and_residuals.md)**
  *Pre-LN vs Post-LN vs Pre-RMSNorm mathematical efficiency, SwiGLU gated activations, Residual Stream highway dynamics in 120+ layer LLMs.*
- **[04. The Transformer Family Taxonomy: Encoder-Only vs Decoder-Only vs Seq2Seq](./09_transformers_deep_dive/04_encoder_vs_decoder_vs_seq2seq_taxonomy.md)**
  *BERT/DeBERTa bidirectional masked LM vs LLaMA/GPT causal next-token prediction vs T5/Whisper Seq2Seq cross-attention, architecture selection matrix.*
- **[05. Mixture of Experts (MoE) Transformers: Mixtral, DeepSeek & Sparse Routing](./09_transformers_deep_dive/05_mixture_of_experts_moe_transformers.md)**
  *Sparse FFN blocks, Top-K Gating Routers, Auxiliary Load Balancing Loss, DeepSeek-V3 shared experts, Mixtral 8x7B serving economics.*
- **[06. Efficient Attention: FlashAttention-1/2/3, Sliding Window & Ring Attention](./09_transformers_deep_dive/06_efficient_attention_flashattention_and_long_context.md)**
  *GPU HBM vs SRAM IO hierarchy, Online Softmax algorithm, Mistral Sliding Window Attention (SWA), Ring Attention distributed across 1M+ tokens.*
- **[07. Vision Transformers (ViT), Swin & Multimodal LLM Architectures (CLIP, LLaVA)](./09_transformers_deep_dive/07_vision_and_multimodal_transformers.md)**
  *Image Patch Slicing, Linear Projections, CLS tokens, Swin shifted windows, CLIP contrastive InfoNCE loss, LLaVA 2-layer MLP projection bridge.*
- **[08. Transformer Training, Scaling Laws & Inference Optimization (FSDP, Speculative Decoding, vLLM)](./09_transformers_deep_dive/08_transformer_training_scaling_and_inference_opt.md)**
  *Chinchilla Scaling Laws ($20\text{ tokens/param}$), PyTorch FSDP / DeepSpeed ZeRO-3 sharding, PagedAttention, Speculative Decoding $2.8\times$ speedup.*

---

## 🎯 Recommended Career Learning Roadmaps

```mermaid
journey
    title Recommended 4-Phase Mastery Path
    section Phase 1: Core ML & Deep Learning
      ML Foundations & Optimization: 5: Student
      Neural Networks & Backprop: 5: Student
      Transformer Fundamentals: 5: Student
    section Phase 2: Transformer Mastery & LLMs
      Attention Mechanisms (GQA/MHA): 5: Engineer
      RoPE, RMSNorm & SwiGLU: 5: Engineer
      LLM Internals & Context Windows: 5: Engineer
    section Phase 3: Systems, RAG & Agents
      RAG Systems & Vector DBs: 5: Senior
      Agentic AI Orchestration: 5: Senior
      FlashAttention & MoE Networks: 5: Senior
      Audio & Multimodal Media: 4: Senior
    section Phase 4: Production & Infrastructure
      FSDP, Quantization & Sizing: 5: Architect
      AI Gateways, Ethics & Guardrails: 5: Architect
      Software Testing & GenAI Evals: 5: Architect
      Agile & Git Workflows: 5: Architect
```

1. **The Transformer & LLM Core Specialist Path**:
   `01` $\rightarrow$ `02` $\rightarrow$ `09-01` $\rightarrow$ `09-02` $\rightarrow$ `09-03` $\rightarrow$ `09-04` $\rightarrow$ `09-05` $\rightarrow$ `09-06` $\rightarrow$ `09-08`
2. **The Full-Stack Agentic AI Engineer Path**:
   `01` $\rightarrow$ `02` $\rightarrow$ `03` $\rightarrow$ `04` $\rightarrow$ `06` $\rightarrow$ `07` $\rightarrow$ `10` $\rightarrow$ `11` $\rightarrow$ `12` $\rightarrow$ `13`
3. **The Multimodal & Vision AI Architect Path**:
   `02` $\rightarrow$ `08` $\rightarrow$ `09` $\rightarrow$ `09-07` $\rightarrow$ `09-08` $\rightarrow$ `14`
4. **The AI Reliability & Infrastructure Specialist Path**:
   `14` $\rightarrow$ `09-06` $\rightarrow$ `09-08` $\rightarrow$ `15` $\rightarrow$ `16` $\rightarrow$ `17` $\rightarrow$ `18`

---

## 🛠️ Global Production Technology Stack Matrix

| Domain | Key Production Technologies & Libraries |
| :--- | :--- |
| **Core ML / DL** | `scikit-learn`, `xgboost`, `pytorch`, `torchvision`, `mlflow` |
| **Transformers Core** | `torch.nn.functional.scaled_dot_product_attention`, `flash-attn`, `timm` |
| **LLMs & Tokens** | `tiktoken`, `tokenizers`, `vllm`, `transformers`, `sglang` |
| **Prompting & Schema** | `dspy-ai`, `instructor`, `pydantic-v2`, `promptfoo` |
| **RAG & Search** | `sentence-transformers`, `cohere-sdk`, `bge-reranker`, `ragas`, `trulens` |
| **Vector DBs** | `qdrant-client`, `pinecone-client`, `pgvector`, `milvus` |
| **Audio & Media** | `faster-whisper`, `silero-vad`, `pyannote.audio`, `elevenlabs`, `ffmpeg`, `opencv` |
| **Agentic AI** | `langgraph`, `crewai`, `autogen`, `openai-swarm`, `redis` |
| **AI Gateways** | `litellm`, `semantic-router`, `portkey-ai`, `tenacity` |
| **AI Safety & Ethics** | `presidio-analyzer`, `presidio-anonymizer`, `nemo-guardrails`, `llama-guard` |
| **GPU & Infra** | `nvidia-smi`, `autoawq`, `tensorrt-llm`, `triton-inference-server`, `torch.distributed.fsdp` |
| **Testing & Evals** | `pytest`, `jest`, `playwright`, `puppeteer`, `locust`, `deepeval`, `promptfoo` |
| **Engineering Flow** | `gh-cli`, `jira-rest-client`, `github-actions`, `git` |
