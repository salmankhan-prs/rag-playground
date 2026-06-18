import { generateText } from "ai";
import { llm } from "../models.js";
import type { ChunkWithEmbedding, StrategyResult } from "../types.js";
import { search } from "../vector-store.js";

export async function naiveRAG(
  query: string,
  store: ChunkWithEmbedding[],
): Promise<StrategyResult> {
  const start = Date.now();

  const chunks = await search(store, query, 3);
  const context = chunks.map((c) => c.text).join("\n\n---\n\n");

  const { text } = await generateText({
    model: llm,
    prompt: `Answer the question based only on the provided context. If the context doesn't contain enough information, say so.

Context:
${context}

Question: ${query}`,
  });

  return {
    strategy: "Naive RAG",
    answer: text,
    retrievedChunks: chunks,
    metrics: {
      chunksRetrieved: chunks.length,
      fallbackUsed: false,
      retrievalLoops: 1,
      timeMs: Date.now() - start,
    },
  };
}
