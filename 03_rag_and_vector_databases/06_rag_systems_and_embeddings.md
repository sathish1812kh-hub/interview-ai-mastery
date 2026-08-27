# 06. RAG (Retrieval-Augmented Generation), Embeddings & Advanced Search

---

## 🌟 Layer 1: The Intuition & Mental Model (ELI5)

- **The Big Picture**: RAG connects an LLM to an external, up-to-date knowledge base, grounding its reasoning in factual evidence and eliminating hallucinations.
- **The Open-Book Exam Analogy**:
  - **LLM Alone (Closed-Book Exam)**: The student relies purely on what they memorized months ago during training. If asked about proprietary company data, they guess or hallucinate.
  - **RAG (Open-Book Exam with a Research Librarian)**:
    - When a question is asked, a lightning-fast research librarian (**The Retrieval Engine**) scans 100,000 internal documents, pulls the exact 3 relevant paragraphs, and clips them to the student's exam paper.
    - The LLM reads those paragraphs and writes a cited, factual answer.
- **Embeddings (The Semantic GPS Coordinates)**:
  - Translates text into a 1536-dimensional coordinate vector.
  - `"laptop battery drained"` and `"computer power dying"` sit right next to each other in vector space despite sharing zero identical keywords.
- **Why It Matters**: The enterprise gold standard for private knowledge bases, search engines, and compliance assistants.

---

## ⚙️ Layer 2: Deep Theory & Under-the-Hood Mechanics

```mermaid
flowchart TD
    subgraph Ingestion_Stage["1. Offline Document Ingestion Pipeline"]
        RawDocs[PDF / Confluence / Notion Docs] --> SemanticSplit[Semantic / Parent-Child Chunking]
        SemanticSplit --> DenseEmbed[Bi-Encoder: text-embedding-3 / BGE-m3]
        DenseEmbed --> VectorDB[(Vector DB: Qdrant / Pinecone / pgvector)]
        SemanticSplit --> SparseIndex[(BM25 Lexical Inverted Index)]
    end

    subgraph Retrieval_Stage["2. Online Hybrid Retrieval & Reranking"]
        Query["User Query: 'How to rotate AWS KMS keys?'"] --> QueryTransform[Query Rewriting / HyDE Engine]
        QueryTransform -->|Dense Vector| VectorDB
        QueryTransform -->|Keywords| SparseIndex
        VectorDB -->|Top-50 Dense Candidates| RRF[Reciprocal Rank Fusion - RRF]
        SparseIndex -->|Top-50 Sparse Candidates| RRF
        RRF --> Top30[Top 30 Merged Candidates]
        Top30 --> CrossEncoder[Cross-Encoder Reranker: Cohere / BGE-Reranker]
        CrossEncoder --> Top5[Top 5 High-Precision Grounded Chunks]
    end

    subgraph Generation_Stage["3. Grounded Synthesis & Evals"]
        Top5 --> PromptSynthesis[System Prompt + Context + Query]
        PromptSynthesis --> LLM[Claude 3.5 Sonnet / GPT-4o]
        LLM --> CitedAnswer[Grounded Response with Verified Citations]
    end
```

### 1. Vector Distance Metrics Mathematics
- **Cosine Similarity**:
  $$\text{Sim}_{\text{Cosine}}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2} = \frac{\sum_{i=1}^d u_i v_i}{\sqrt{\sum u_i^2}\sqrt{\sum v_i^2}}$$
  - Invariant to vector magnitude; evaluates pure angular semantic orientation.
- **Dot Product (Inner Product)**:
  $$\mathbf{u} \cdot \mathbf{v} = \sum_{i=1}^d u_i v_i$$
  - Identical to Cosine Similarity when vectors are pre-normalized to unit length ($\|\mathbf{u}\|_2 = 1.0$), but $3\times$ faster to compute.
- **Euclidean Distance ($L_2$)**:
  $$d_{L_2}(\mathbf{u}, \mathbf{v}) = \sqrt{\sum_{i=1}^d (u_i - v_i)^2}$$

### 2. Two-Stage Retrieval Paradigm (Bi-Encoder vs Cross-Encoder)
- **Stage 1: Bi-Encoder (Approximate Nearest Neighbors - ANN)**:
  - Computes query vector $E(q)$ and document vectors $E(d_i)$ independently.
  - Complexity: $O(1)$ search over millions via HNSW; fast but misses token-level interaction.
- **Stage 2: Cross-Encoder (Reranker - Cohere / BGE-Reranker)**:
  - Concatenates $[q; d_i]$ and feeds it through a full cross-attention transformer:
    $$\text{Score}(q, d_i) = \text{Transformer}([q; d_i])$$
  - Full cross-token interaction captures subtle semantic nuance; applied strictly to Top 30–50 candidates.

### 3. Advanced Query Transformation & Fusion
- **HyDE (Hypothetical Document Embeddings - Gao et al.)**:
  - Step 1: LLM generates a hypothetical answer to the query.
  - Step 2: Embed the hypothetical answer and search the vector DB (bridges query-document semantic length asymmetry).
- **Reciprocal Rank Fusion (RRF)**:
  - Merges dense and sparse keyword rankings:
    $$RRF(d) = \sum_{m \in M} \frac{1}{k + r_m(d)} \quad (k \approx 60)$$

### 4. The RAG Triad Evaluation Metrics (Ragas Framework)
1. **Faithfulness**: Proportion of claims in the generated answer directly entailed by the retrieved context.
2. **Answer Relevance**: Semantic similarity between user query and generated answer.
3. **Context Precision**: Rank-weighted ratio of ground-truth relevant chunks in the retrieved context.

---

## 🏢 Layer 3: Real-Time Production Use Case & System Architecture

### Scenario: Enterprise IT/HR Knowledge Assistant over 100,000 Confluence Pages with Role ACLs

```mermaid
sequenceDiagram
    autonumber
    actor Employee as Staff Engineer (Role: Engineering, Org: US)
    participant Gateway as RAG API Gateway
    participant QueryEngine as Hybrid Search & HyDE Engine
    participant Qdrant as Qdrant Vector Cluster (Payload ACL Filter)
    participant Cohere as Cohere Rerank API (v3)
    participant LLM as Claude 3.5 Sonnet

    Employee->>Gateway: POST /v1/query {"question": "How to initiate emergency Kubernetes cluster failover?"}
    Gateway->>QueryEngine: Generate Query Embedding + BM25 Tokens
    QueryEngine->>Qdrant: Hybrid Search + Filter: {acl_groups: {$in: ["engineering", "all_staff"]}}
    Qdrant-->>QueryEngine: Return 40 Dense + Sparse Chunks
    QueryEngine->>Cohere: Rerank(Query, 40 Chunks, top_n=4)
    Cohere-->>QueryEngine: Top 4 Highest-Relevance Documents (Scores > 0.89)
    QueryEngine->>LLM: Prompt with Top 4 Grounded Passages
    LLM-->>Gateway: Synthesized Answer + Verified Confluence Links
    Gateway-->>Employee: Render Final Answer with Source Citations
```

---

## 🛠️ Layer 4: Production Tech Stack & Practical Code

### Production Tech Stack
- **Embedding Models**: `text-embedding-3-large` (OpenAI), `BAAI/bge-large-en-v1.5`, `Voyage-3`.
- **Rerankers**: `cohere-rerank-v3`, `BAAI/bge-reranker-large`.
- **Vector DBs**: `Qdrant`, `Pinecone`, `pgvector`.
- **Evaluation**: `ragas`, `deepeval`.

### Production Code: Two-Stage Hybrid Search with BGE Embeddings and Cohere Reranker

```python
import os
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
import cohere
import numpy as np

class ProductionHybridRAG:
    def __init__(self, cohere_api_key: str):
        # 1. Initialize Bi-Encoder for Dense Vectors
        self.embedder = SentenceTransformer("BAAI/bge-large-en-v1.5")
        # 2. Initialize Cohere Cross-Encoder Client
        self.cohere_client = cohere.Client(cohere_api_key)
        self.corpus: List[str] = []
        self.corpus_embeddings: np.ndarray = np.empty((0, 1024))

    def index_documents(self, documents: List[str]):
        self.corpus.extend(documents)
        embeddings = self.embedder.encode(documents, normalize_embeddings=True)
        self.corpus_embeddings = np.vstack([self.corpus_embeddings, embeddings]) if self.corpus_embeddings.size else embeddings

    def retrieve_and_rerank(self, query: str, top_k_dense: int = 20, top_n_final: int = 3) -> List[Dict[str, Any]]:
        # Step 1: Stage-1 Bi-Encoder Dense Search
        query_emb = self.embedder.encode([query], normalize_embeddings=True)[0]
        scores = np.dot(self.corpus_embeddings, query_emb)
        top_indices = np.argsort(scores)[::-1][:top_k_dense]
        candidates = [self.corpus[idx] for idx in top_indices]

        # Step 2: Stage-2 Cross-Encoder Reranking
        rerank_response = self.cohere_client.rerank(
            model="rerank-english-v3.0",
            query=query,
            documents=candidates,
            top_n=top_n_final,
            return_documents=True
        )

        results = []
        for item in rerank_response.results:
            results.append({
                "document": item.document.text,
                "relevance_score": item.relevance_score,
                "initial_rank": item.index
            })
        return results

# Verification
if __name__ == "__main__":
    rag = ProductionHybridRAG(cohere_api_key=os.environ.get("COHERE_API_KEY", "mock-key"))
    docs = [
        "Kubernetes failover protocol requires promoting standby cluster in region us-east-1.",
        "Employee expense reimbursements must be submitted within 30 days.",
        "AWS KMS key rotation is enabled by setting enable_key_rotation=true in Terraform."
    ]
    rag.index_documents(docs)
    print("Hybrid RAG engine indexed and initialized.")
```

---

## 🚨 Layer 5: Edge Cases, Failure Modes & Staff-Level War Stories

- **Chunk Fragmentation (Severing Tables & Markdown)**:
  - *Symptom*: LLM hallucinates prices because the table header was placed in Chunk 1 and the data row in Chunk 2.
  - *Root Cause*: Naive character splitting without syntax tree awareness.
  - *Staff-Level Fix*: Use **AST/Markdown-Aware Chunkers** that treat tables, JSON blocks, and code definitions as non-splittable atomic nodes.
- **Retrieval Poisoning / Stale Document Contradiction**:
  - *Symptom*: Model returns an obsolete 2018 vacation policy instead of the current 2024 policy.
  - *Root Cause*: Outdated documents have higher vector similarity due to denser keyword overlap.
  - *Staff-Level Fix*: Enforce **Metadata Pre-Filtering (`is_active=True`, `valid_until > NOW()`)** and pass temporal recency scores into the reranking formula.
- **Embedding Model Dimension & Space Mismatch**:
  - *Symptom*: Upgrading embedding model causes all searches to return random noise.
  - *Root Cause*: Attempting to query an index created with `text-embedding-ada-002` (1536 dim) using `text-embedding-3-large` (3072 dim).
  - *Staff-Level Fix*: Enforce strict collection immutability. Maintain Blue/Green vector index deployments when upgrading embedding models.
