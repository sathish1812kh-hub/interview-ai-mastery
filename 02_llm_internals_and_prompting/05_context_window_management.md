# 05. Context Window Management, Long Context & Token Optimization

---

## 🌟 Layer 1: The Intuition & Mental Model (ELI5)

- **The Big Picture**: Managing how much text an LLM can process simultaneously, ensuring critical facts are neither truncated nor forgotten in massive document prompts.
- **The Student Desk vs The Football Field**:
  - **4k Context (Small Desk)**: You can only hold 2 open notebook pages. To read a 500-page book, you must constantly read, summarize, and discard pages.
  - **1M+ Context (Football Field)**: You can lay out 1,000 open books across an entire football field.
- **The "Lost in the Middle" Catch**:
  - Even on a football field, your eyes naturally focus on books right at your feet (**Prompt Start**) and books near the stadium exit (**Prompt End**).
  - Books sitting in the 50-yard line (**Prompt Middle**) get blurry and forgotten unless explicitly highlighted.
- **Prompt Caching (The Persistent Whiteboard)**:
  - Instead of re-reading the same 50,000-word corporate manual for every customer query, the LLM keeps the precomputed memory in GPU VRAM, cutting query latency by 90% and cost by 80%.

---

## ⚙️ Layer 2: Deep Theory & Under-the-Hood Mechanics

```mermaid
flowchart TD
    subgraph ChunkingStrategies["Document Chunking Taxonomy"]
        Doc[Large 200-Page Document] --> Fixed["1. Fixed-Size Chunking (512 tokens + 50 overlap)"]
        Doc --> Recursive["2. Recursive Character Split (Paragraphs -> Sentences)"]
        Doc --> Semantic["3. Semantic Distance Split (Embedding Distance Spikes)"]
        Doc --> Hierarchical["4. Parent-Child Chunking (Index 128t, Retrieve 1024t)"]
    end

    subgraph AttentionPhenomenon["Long-Context Attention Mechanics"]
        U_Curve["'Lost in the Middle' U-Shaped Attention Curve"]
        U_Curve --> Primacy["Primacy Effect: Tokens 0-10% have high attention weights"]
        U_Curve --> Recency["Recency Effect: Tokens 90-100% have high attention weights"]
        U_Curve --> MiddleDip["Middle Dip: Retrieval accuracy drops by up to 40% in 30-70% zone"]
    end
```

### 1. The Chunking Strategies Taxonomy
- **Fixed-Size Chunking with Overlap**:
  - Slices text every $N$ tokens (e.g., 512 tokens with 10% overlap).
  - Pros: Blazing fast compute; Cons: Frequently cuts sentences, tables, and code functions in half.
- **Recursive Character Chunking**:
  - Recursively splits by separator hierarchy: `["\n\n", "\n", " ", ""]`.
  - Pros: Preserves natural paragraph and sentence boundaries.
- **Semantic Chunking**:
  - Computes cosine embedding distance between consecutive sentences. When distance exceeds a percentile threshold (e.g. 90th percentile), a new chunk boundary is created.
- **Parent-Child (Hierarchical) Chunking**:
  - Small "Child" chunks (128 tokens) are indexed into vector databases for high-precision retrieval.
  - When retrieved, the larger "Parent" chunk (1024 tokens) is sent to the LLM context to preserve full surrounding context.

### 2. The "Lost in the Middle" Theoretical Proof (Liu et al., 2023)
- When needle facts are placed in the middle ($30\% - 70\%$) of context windows $\ge 32\text{k}$ tokens, retrieval accuracy decreases significantly across all major frontier models.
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

### Scenario: 500-Page M&A Contract Audit Engine with Anthropic Prompt Caching

```mermaid
sequenceDiagram
    autonumber
    actor LegalAnalyst as Legal Associate
    participant Backend as FastAPI Gateway
    participant CacheEngine as Anthropic Prompt Caching Engine
    participant LLM as Claude 3.5 Sonnet (200k Context)

    LegalAnalyst->>Backend: Upload 150-Page Merger Agreement PDF
    Backend->>Backend: Parse & Build 75,000-Token Master Context Dossier
    
    LegalAnalyst->>Backend: Query 1: "Extract all change-of-control clauses"
    Backend->>CacheEngine: Send Master Dossier with cache_control: {"type": "ephemeral"} + Query 1
    CacheEngine->>LLM: Compute & Write KV-Cache to VRAM (Cache Write: 75k tokens, TTFT: 3.8s)
    LLM-->>Backend: Return Extracted Clauses
    Backend-->>LegalAnalyst: Render Results
    
    LegalAnalyst->>Backend: Query 2: "Are there non-compete covenants in California?"
    Backend->>CacheEngine: Send Same Master Dossier + Query 2
    CacheEngine->>LLM: Instant KV-Cache Read (Cache Hit: 75k tokens, TTFT: 0.3s, 90% Cost Reduction)
    LLM-->>Backend: Return Non-Compete Analysis
    Backend-->>LegalAnalyst: Render Results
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
                "text": "You are a Senior Legal Compliance Auditor. Answer strictly using the dossier."
            },
            {
                "type": "text",
                "text": master_dossier_text,
                # Explicit cache breakpoint: caches entire 75k+ token prefix in VRAM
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
  - *Symptom*: Legal contract analysis silently misses Section 10 through 15 without throwing an exception.
  - *Root Cause*: Naive client wrappers slice prompts exceeding token limits from the end without warning.
  - *Staff-Level Fix*: Enforce strict client-side token counting assertions (`assert count_tokens(prompt) <= max_limit`) before making API calls.
