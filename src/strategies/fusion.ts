import { generateObject, generateText } from "ai";
import { z } from "zod";
import { llm } from "../models.js";
import type { ChunkWithEmbedding, RetrievedChunk, StrategyResult } from "../types.js";
import { search } from "../vector-store.js";

const RRF_K = 60;

function reciprocalRankFusion(
  rankedLists: RetrievedChunk[][],
): RetrievedChunk[] {
  const scores = new Map<string, { chunk: RetrievedChunk; score: number }>();

  for (const list of rankedLists) {
    for (let rank = 0; rank < list.length; rank++) {
      const chunk = list[rank];
      const key = chunk.text.slice(0, 100);
      const existing = scores.get(key);
      const rrfScore = 1 / (rank + 1 + RRF_K);

      if (existing) {
        existing.score += rrfScore;
      } else {
        scores.set(key, { chunk, score: rrfScore });
      }
    }
  }

  return Array.from(scores.values())
    .sort((a, b) => b.score - a.score)
    .map((entry) => entry.chunk);
}

export async function fusionRAG(
  query: string,
  store: ChunkWithEmbedding[],
): Promise<StrategyResult> {
  const start = Date.now();

  const { object } = await generateObject({
    model: llm,
    schema: z.object({
      queries: z
        .array(z.string())
        .describe("4 diverse reformulations of the original query"),
    }),
    prompt: `Generate 4 different reformulations of this query. Each should approach the topic from a different angle to maximize retrieval coverage.

Original query: ${query}`,
  });

  const allQueries = [query, ...object.queries];

  const rankedLists = await Promise.all(
    allQueries.map((q) => search(store, q, 5)),
  );

  const fused = reciprocalRankFusion(rankedLists).slice(0, 3);
  const context = fused.map((c) => c.text).join("\n\n---\n\n");

  const { text } = await generateText({
    model: llm,
    prompt: `Answer the question based only on the provided context. If the context doesn't contain enough information, say so.

Context:
${context}

Question: ${query}`,
  });

  return {
    strategy: "RAG Fusion",
    answer: text,
    retrievedChunks: fused,
    metrics: {
      chunksRetrieved: fused.length,
      fallbackUsed: false,
      retrievalLoops: allQueries.length,
      timeMs: Date.now() - start,
    },
  };
}
