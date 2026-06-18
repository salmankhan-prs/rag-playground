import { embed, generateText } from "ai";
import { embeddingModel, llm } from "../models.js";
import type { ChunkWithEmbedding, StrategyResult } from "../types.js";
import { searchWithEmbedding } from "../vector-store.js";

export async function hydeRAG(
  query: string,
  store: ChunkWithEmbedding[],
): Promise<StrategyResult> {
  const start = Date.now();

  const { text: hypothetical } = await generateText({
    model: llm,
    prompt: `Write a detailed paragraph that would be a perfect answer to this question. Do not say you are generating a hypothetical answer — just write the answer directly.

Question: ${query}`,
  });

  const { embedding: hydeEmbedding } = await embed({
    model: embeddingModel,
    value: hypothetical,
  });

  const chunks = await searchWithEmbedding(store, hydeEmbedding, 3);
  const context = chunks.map((c) => c.text).join("\n\n---\n\n");

  const { text } = await generateText({
    model: llm,
    prompt: `Answer the question based only on the provided context. If the context doesn't contain enough information, say so.

Context:
${context}

Question: ${query}`,
  });

  return {
    strategy: "HyDE",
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
