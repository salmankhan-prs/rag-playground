import fs from "fs";
import path from "path";
import { cosineSimilarity, embed } from "ai";
import { embeddingModel } from "./models.js";
import type { ChunkWithEmbedding, RetrievedChunk } from "./types.js";

const STORE_PATH = path.join(process.cwd(), "vector.store.json");

export function saveStore(chunks: ChunkWithEmbedding[]): void {
  fs.writeFileSync(STORE_PATH, JSON.stringify(chunks));
}

export function loadStore(): ChunkWithEmbedding[] {
  if (!fs.existsSync(STORE_PATH)) {
    throw new Error(
      "Vector store not found. Run `pnpm ingest` first to build the index.",
    );
  }
  return JSON.parse(fs.readFileSync(STORE_PATH, "utf-8"));
}

export async function search(
  store: ChunkWithEmbedding[],
  query: string,
  topK = 3,
): Promise<RetrievedChunk[]> {
  const { embedding: queryEmbedding } = await embed({
    model: embeddingModel,
    value: query,
  });

  return store
    .map((chunk) => ({
      text: chunk.text,
      source: chunk.source,
      similarity: cosineSimilarity(queryEmbedding, chunk.embedding),
    }))
    .sort((a, b) => b.similarity - a.similarity)
    .slice(0, topK);
}

export async function searchWithEmbedding(
  store: ChunkWithEmbedding[],
  queryEmbedding: number[],
  topK = 3,
): Promise<RetrievedChunk[]> {
  return store
    .map((chunk) => ({
      text: chunk.text,
      source: chunk.source,
      similarity: cosineSimilarity(queryEmbedding, chunk.embedding),
    }))
    .sort((a, b) => b.similarity - a.similarity)
    .slice(0, topK);
}
