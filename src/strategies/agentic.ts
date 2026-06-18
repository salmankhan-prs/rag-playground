import { generateText, jsonSchema, tool } from "ai";
import { llm } from "../models.js";
import type { ChunkWithEmbedding, RetrievedChunk, StrategyResult } from "../types.js";
import { search } from "../vector-store.js";

export async function agenticRAG(
  query: string,
  store: ChunkWithEmbedding[],
): Promise<StrategyResult> {
  const start = Date.now();
  const allRetrieved: RetrievedChunk[] = [];
  let loops = 0;

  const { text } = await generateText({
    model: llm,
    maxSteps: 5,
    tools: {
      retrieve: tool({
        description:
          "Search the knowledge base for chunks relevant to a query. Use this to gather context before answering.",
        parameters: jsonSchema<{ searchQuery: string }>({
          type: "object",
          properties: {
            searchQuery: {
              type: "string",
              description: "The search query to find relevant documents",
            },
          },
          required: ["searchQuery"],
          additionalProperties: false,
        }),
        execute: async ({ searchQuery }) => {
          loops++;
          const results = await search(store, searchQuery, 3);
          allRetrieved.push(...results);
          return results.map((r) => ({
            text: r.text,
            similarity: r.similarity.toFixed(3),
          }));
        },
      }),
      refineQuery: tool({
        description:
          "Generate a refined search query based on what you've found so far. Use when initial results are insufficient.",
        parameters: jsonSchema<{ originalQuery: string; refinedQuery: string; reason: string }>({
          type: "object",
          properties: {
            originalQuery: { type: "string" },
            refinedQuery: { type: "string", description: "A more specific or alternative query" },
            reason: { type: "string", description: "Why you are refining the query" },
          },
          required: ["originalQuery", "refinedQuery", "reason"],
          additionalProperties: false,
        }),
        execute: async ({ refinedQuery }) => {
          loops++;
          const results = await search(store, refinedQuery, 3);
          allRetrieved.push(...results);
          return results.map((r) => ({
            text: r.text,
            similarity: r.similarity.toFixed(3),
          }));
        },
      }),
    },
    prompt: `You are a research assistant with access to a knowledge base. Answer the user's question by retrieving relevant documents.

Strategy:
1. Start by searching for the most relevant documents
2. If the results don't fully cover the question, refine your query and search again
3. Once you have sufficient context, provide a comprehensive answer

Question: ${query}`,
  });

  const uniqueChunks = Array.from(
    new Map(allRetrieved.map((c) => [c.text.slice(0, 100), c])).values(),
  );

  return {
    strategy: "Agentic RAG",
    answer: text,
    retrievedChunks: uniqueChunks,
    metrics: {
      chunksRetrieved: uniqueChunks.length,
      fallbackUsed: false,
      retrievalLoops: loops,
      timeMs: Date.now() - start,
    },
  };
}
