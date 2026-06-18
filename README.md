# rag-playground

Compare 5 RAG retrieval strategies against the same knowledge base, side by side.

Built to understand when each retrieval approach works best and how they differ on the same query.

## Strategies

| Strategy | What it does |
|---|---|
| **Naive** | Embed query → cosine similarity → top-k → generate |
| **HyDE** | Generate hypothetical answer → embed that instead → retrieve → generate |
| **RAG Fusion** | Generate 4 query variants → retrieve for each → merge with Reciprocal Rank Fusion → generate |
| **Corrective** | Retrieve → LLM scores each chunk's relevance → if score < threshold, fall back to web search (Tavily) → generate |
| **Agentic** | Agent with `retrieve` and `refineQuery` tools decides when and how to search, loops until it has enough context |

## Stack

- **Vercel AI SDK v6** — `generateText`, `generateObject`, `embed`, `embedMany`, `tool`, `cosineSimilarity`
- **OpenAI** — `gpt-4o-mini` for generation, `text-embedding-3-small` for embeddings
- **Tavily** — web search fallback for Corrective RAG (optional)
- **Zod** — structured output schemas for query generation and relevance scoring
- In-memory vector store with cosine similarity (zero external services)

## Setup

```bash
git clone https://github.com/salmankhan-prs/rag-playground.git
cd rag-playground
pnpm install
cp .env.example .env
# Add your OPENAI_API_KEY to .env
# Optionally add TAVILY_API_KEY for Corrective RAG web fallback
```

## Usage

**1. Index the knowledge base**

```bash
pnpm ingest
```

Chunks markdown files from `data/`, embeds them, saves to `vector.store.json`.

**2. Query with a specific strategy**

```bash
pnpm query "What is the difference between RAG and fine-tuning?" --strategy=naive
pnpm query "How does RLHF work?" --strategy=hyde
pnpm query "Explain agentic RAG" --strategy=agentic
```

**3. Compare all strategies on one query**

```bash
pnpm compare "What is the difference between RAG and fine-tuning?"
```

Output:

```
Strategy          | Chunks | Loops | Fallback | Time
-----------------------------------------------------------
Naive RAG         | 3      | 1     | No       | 1180ms
HyDE              | 3      | 1     | No       | 1850ms
RAG Fusion        | 3      | 5     | No       | 3200ms
Corrective RAG    | 2      | 1     | No       | 2900ms
Agentic RAG       | 5      | 2     | No       | 4100ms
```

## How each strategy works

### Naive RAG
Standard retrieve-and-generate. Embeds the query, finds top-k similar chunks via cosine similarity, passes them as context.

### HyDE (Hypothetical Document Embedding)
Before retrieval, asks the LLM to write a hypothetical answer. Embeds that hypothetical answer (which contains richer vocabulary) and uses it as the search vector. Retrieves better chunks for vague or short queries.

### RAG Fusion
Uses `generateObject` with Zod to produce 4 query reformulations. Retrieves for each variant. Merges all results using Reciprocal Rank Fusion (RRF) — documents that rank high across multiple query variants get the best final score.

### Corrective RAG (CRAG)
After retrieval, uses `generateObject` to score each chunk's relevance to the query (0-1). If average relevance drops below 0.6, falls back to Tavily web search. Filters out low-relevance chunks before generation.

### Agentic RAG
Uses Vercel AI SDK's `generateText` with `maxSteps` and two tools: `retrieve` (search the vector store) and `refineQuery` (reformulate and search again). The agent autonomously decides how many retrieval rounds it needs.

## Project structure

```
src/
├── ingest.ts              # Chunk → embed → save to vector store
├── main.ts                # CLI: single strategy queries
├── compare.ts             # CLI: run all 5, print comparison table
├── types.ts               # Shared interfaces
├── vector-store.ts        # In-memory store with cosine similarity
└── strategies/
    ├── naive.ts
    ├── hyde.ts
    ├── fusion.ts
    ├── corrective.ts
    └── agentic.ts
data/
└── knowledge-base.md      # Source documents (replace with your own)
```

## Adding your own data

Drop any `.md` files into `data/` and re-run `pnpm ingest`. The chunker splits on paragraph boundaries with configurable chunk size and overlap.

## License

MIT
