# 05. Context Window Management, Long Context & Token Optimization

---

## 🌟 Layer 1: The Intuition & Mental Model (Developer Perspective)

- **The Big Picture**: Efficiently managing the active working context of LLMs when querying 50,000-line code monorepos, massive architectural RFCs, and legal documents without hitting latency walls or memory crashes.
- **The Monorepo Search Analogy (Small Window vs 1M+ Window)**:
  - **4k Context**: You can only inspect 2 small Python files at a time. To analyze a 50-file repository, you must iteratively summarize each file and discard details.
  - **1M+ Context**: You can load the entire git repository codebase into context in a single prompt.
- **The "Lost in the Middle" Problem in Codebases**:
  - Even in a 1M context window, LLM attention is non-uniform: models pay highest attention to files placed at the top (Prompt Start) and bottom (User Query), but frequently miss function declarations buried in the middle (tokens 30%–70%).
- **Prompt Prefix Caching (GPU L2 Cache for LLMs)**:
  - When 1,000 developers query the same 80,000-token codebase documentation, the inference engine hashes the prefix and caches the precomputed KV-cache in GPU VRAM, cutting query latency by 90% and API cost by 80%.
- **Why It Matters**: Enables fast, cost-effective full-codebase reasoning, automated PR code review bots, and legal contract analysis.

---

## ⚙️ Layer 2: Deep Theory & Under-the-Hood Mechanics

```mermaid
flowchart TD
    subgraph ChunkingTaxonomy["Document Chunking Taxonomy"]
        Repo[50,000-Line Code Monorepo] --> Fixed["1. Fixed-Size Chunking (512 tokens + 50 overlap)"]
        Repo --> Recursive["2. Recursive AST Split (Classes -> Functions -> Blocks)"]
        Repo --> Semantic["3. Semantic Distance Split (Embedding Distance Spikes)"]
        Repo --> Hierarchical["4. Parent-Child Chunking (Index 128t, Retrieve 1024t)"]
    end

    subgraph AttentionPhenomenon["Long-Context Attention Mechanics"]
        U_Curve["'Lost in the Middle' U-Shaped Attention Curve"]
        U_Curve --> Primacy["Primacy Effect: Tokens 0-10% receive high attention weights"]
        U_Curve --> Recency["Recency Effect: Tokens 90-100% receive high attention weights"]
        U_Curve --> MiddleDip["Middle Dip: Retrieval accuracy drops by up to 40% in 30-70% zone"]
    end
```

### 1. The Chunking Strategies Taxonomy
- **Fixed-Size Chunking with Overlap**:
  - Slices text every $N$ tokens (e.g. 512 tokens with 50-token overlap). Simple, but risks splitting a function signature from its body.
- **Recursive AST-Aware Chunking (for Code)**:
  - Splits source code based on Abstract Syntax Tree (AST) grammar nodes (e.g. keeps entire classes and methods intact).
- **Semantic Chunking**:
  - Computes cosine embedding distance between consecutive sentences. When distance exceeds a percentile threshold (e.g. 90th percentile), a new chunk boundary is created.
- **Parent-Child (Hierarchical) Chunking**:
  - Small "Child" chunks (128 tokens) are indexed into vector databases for high-precision retrieval.
  - When retrieved, the larger "Parent" chunk (1024 tokens) is sent to the LLM context to preserve full surrounding context.

### 2. The "Lost in the Middle" Theoretical Proof (Liu et al., 2023)
- When critical function declarations or facts are placed in the middle ($30\% - 70\%$) of context windows $\ge 32\text{k}$ tokens, retrieval accuracy decreases significantly across all major frontier models.
- **Attention Entropy Dilution**: The Softmax denominator $\sum_{j=1}^S e^{q \cdot k_j / \sqrt{d_k}}$ sums over tens of thousands of tokens, diluting the attention mass allocated to middle tokens.
- **Architectural Placement Standard**:
  1. Top of Context (0-10%): Core Instructions, Personas, Output JSON Schemas.
  2. Middle of Context (10-90%): Reference Data, Raw Retrieved Documents, Knowledge Context.
  3. Bottom of Context (90-100%): User Query and Final Formatting Directives.

### 3. Prompt Caching Mechanics (Anthropic / OpenAI / DeepSeek)
- **Prefix Hashing**: The API computes a SHA-256 hash over consecutive 1,024-token prompt prefix blocks.
- **KV-Cache Reuse**: If a matching hash exists in GPU VRAM from a recent request, the prefill phase is skipped ($O(0)$ prefill compute).
- **Economic Impact**: **90% lower Time-to-First-Token (TTFT)** (e.g. 4s $\rightarrow$ 250ms) and **50–80% API cost discount**.

---

## 🏢 Layer 3: Real-Time Production Use Case & System Architecture

### Scenario: 50,000-Line Codebase Monorepo Analysis Engine with Anthropic Prompt Caching

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Software Engineer
    participant Gateway as FastAPI Gateway
    participant CacheEngine as Anthropic Prompt Caching Engine
    participant LLM as Claude 3.5 Sonnet (200k Context)

    Dev->>Gateway: Submit Git Repo (50k Lines of Code / 80k Tokens)
    Gateway->>Gateway: Parse & Build 80,000-Token Master Codebase Dossier
    
    Dev->>Gateway: Query 1: "Find all unhandled Stripe webhook exceptions"
    Gateway->>CacheEngine: Send Master Dossier with cache_control: {"type": "ephemeral"} + Query 1
    CacheEngine->>LLM: Compute & Write KV-Cache to VRAM (Cache Write: 80k tokens, TTFT: 4.1s)
    LLM-->>Gateway: Return Vulnerability Trace
    Gateway-->>Dev: Render Results
    
    Dev->>Gateway: Query 2: "Where is the database connection pool initialized?"
    Gateway->>CacheEngine: Send Same Master Dossier + Query 2
    CacheEngine->>LLM: Instant KV-Cache Read (Cache Hit: 80k tokens, TTFT: 0.35s, 90% Cost Reduction)
    LLM-->>Gateway: Return Initialization File & Line Number
    Gateway-->>Dev: Render Results
```

---

## 🛠️ Layer 4: Production Tech Stack & Practical Code

### Production Tech Stack
- **Chunking Engines**: `langchain-text-splitters`, `llama-index-core`.
- **Token Profiling**: `tiktoken`, `tokenizers`.
- **Long-Context APIs**: Anthropic Prompt Caching API, OpenAI Context Caching.

### Production Code: Semantic Chunking & Anthropic Prompt Caching Implementation

```python
import os
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai.embeddings import OpenAIEmbeddings
import anthropic

# 1. Semantic Chunking Implementation
def chunk_document_semantically(raw_document_text: str):
    """
    Splits text dynamically based on embedding distance spikes between sentences.
    """
    embeddings = OpenAIEmbeddings(api_key=os.environ.get("OPENAI_API_KEY", "mock-key"))
    
    splitter = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=90 # Create chunk boundary at 90th percentile distance spikes
    )
    
    chunks = splitter.create_documents([raw_document_text])
    print(f"Generated {len(chunks)} semantically coherent chunks.")
    return chunks

# 2. Anthropic Prompt Caching Implementation
def run_prompt_cached_long_query(master_dossier_text: str, user_question: str) -> str:
    """
    Leverages Anthropic Prompt Caching to persist up to 200k tokens of context in GPU VRAM.
    """
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", "mock-key"))
    
    response = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": "You are a Senior Systems Architect. Analyze the provided codebase with extreme precision."
            },
            {
                "type": "text",
                "text": master_dossier_text,
                # Explicit cache breakpoint: caches entire 80k+ token prefix in VRAM
                "cache_control": {"type": "ephemeral"}
            }
        ],
        messages=[
            {"role": "user", "content": user_question}
        ]
    )
    
    usage = response.usage
    print(f"Cache Read Tokens:    {getattr(usage, 'cache_read_input_tokens', 0)}")
    print(f"Cache Created Tokens: {getattr(usage, 'cache_creation_input_tokens', 0)}")
    return response.content[0].text
```

---

## 🚨 Layer 5: Edge Cases, Failure Modes & Staff-Level War Stories

- **Dynamic Timestamp Cache Busting Bug**:
  - *Symptom*: Enterprise API monthly bill surges from $5,000 to $45,000; cache hit rate is 0%.
  - *Root Cause*: A developer added `f"Current Date: {datetime.now()}"` at line 1 of the system prompt. Because the string changes every second, prefix hashes never match.
  - *Staff-Level Fix*: Keep static, cacheable reference text strictly deterministic. Append dynamic parameters (timestamps, user IDs) to the *end* of the prompt.
- **Time-to-First-Token (TTFT) Latency Wall**:
  - *Symptom*: Users wait 12 seconds before the first word appears on a 100k-token prompt.
  - *Root Cause*: In un-cached long contexts, prefill requires processing all 100k tokens in a massive matrix multiplication before generating token 1.
  - *Staff-Level Fix*: Enforce Prompt Caching or use RAG retrieval to compress the prompt from 100k to the top 4k most relevant tokens.
- **Silent Truncation by Client SDKs**:
  - *Symptom*: Monorepo code analysis silently misses files 40 through 50 without throwing an exception.
  - *Root Cause*: Naive client wrappers slice prompts exceeding token limits from the end without warning.
  - *Staff-Level Fix*: Enforce strict client-side token counting assertions (`assert count_tokens(prompt) <= max_limit`) before making API calls.
