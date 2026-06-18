import { generateObject, generateText } from "ai";
import { z } from "zod";
import { llm } from "../models.js";
import type { ChunkWithEmbedding, RetrievedChunk, StrategyResult } from "../types.js";
import { search } from "../vector-store.js";

const RELEVANCE_THRESHOLD = 0.6;

async function webSearchFallback(query: string): Promise<string | null> {
  const apiKey = process.env.TAVILY_API_KEY;
  if (!apiKey) return null;

  try {
    const { tavily } = await import("@tavily/core");
    const tvly = tavily({ apiKey });
    const response = await tvly.search(query, { maxResults: 3 });
    return response.results.map((r: { content: string }) => r.content).join("\n\n");
  } catch {
    return null;
  }
}

export async function correctiveRAG(
  query: string,
  store: ChunkWithEmbedding[],
): Promise<StrategyResult> {
  const start = Date.now();
  let fallbackUsed = false;

  const chunks = await search(store, query, 5);

  const { object: evaluation } = await generateObject({
    model: llm,
    schema: z.object({
      scores: z.array(
        z.object({
          index: z.number(),
          relevance: z
            .number()
            .min(0)
            .max(1)
            .describe("How relevant this chunk is to the query, 0-1"),
        }),
      ),
    }),
    prompt: `Rate the relevance of each retrieved chunk to the query. Score 0-1 where 1 is perfectly relevant.

Query: ${query}

${chunks.map((c, i) => `Chunk ${i}:\n${c.text}`).join("\n\n")}`,
  });

  const avgScore =
    evaluation.scores.reduce((sum, s) => sum + s.relevance, 0) /
    evaluation.scores.length;

  let finalChunks: RetrievedChunk[];
  let webContext = "";

  if (avgScore < RELEVANCE_THRESHOLD) {
    const webResults = await webSearchFallback(query);
    if (webResults) {
      fallbackUsed = true;
      webContext = `\n\nWeb search results:\n${webResults}`;
    }
    finalChunks = chunks
      .filter((_, i) => {
        const score = evaluation.scores.find((s) => s.index === i);
        return score && score.relevance >= 0.4;
      })
      .slice(0, 2);
  } else {
    finalChunks = chunks
      .filter((_, i) => {
        const score = evaluation.scores.find((s) => s.index === i);
        return score && score.relevance >= 0.5;
      })
      .slice(0, 3);
  }

  const context =
    finalChunks.map((c) => c.text).join("\n\n---\n\n") + webContext;

  const { text } = await generateText({
    model: llm,
    prompt: `Answer the question based on the provided context. If web search results are included, prefer them for up-to-date information.

Context:
${context}

Question: ${query}`,
  });

  return {
    strategy: "Corrective RAG",
    answer: text,
    retrievedChunks: finalChunks,
    metrics: {
      chunksRetrieved: finalChunks.length,
      fallbackUsed,
      retrievalLoops: 1,
      timeMs: Date.now() - start,
    },
  };
}
