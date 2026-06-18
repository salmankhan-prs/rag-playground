import fs from "fs";
import path from "path";
import { embedMany } from "ai";
import { config } from "dotenv";
import { embeddingModel } from "./models.js";
import type { ChunkWithEmbedding } from "./types.js";
import { saveStore } from "./vector-store.js";

config();

function chunkText(
  text: string,
  maxChunkSize = 800,
  overlap = 100,
): string[] {
  const paragraphs = text.split(/\n{2,}/);
  const chunks: string[] = [];
  let current = "";

  for (const para of paragraphs) {
    const trimmed = para.trim();
    if (!trimmed) continue;

    if (current.length + trimmed.length + 1 > maxChunkSize && current.length > 0) {
      chunks.push(current.trim());
      const words = current.split(" ");
      const overlapWords = words.slice(-Math.ceil(overlap / 5));
      current = overlapWords.join(" ") + " " + trimmed;
    } else {
      current += (current ? "\n\n" : "") + trimmed;
    }
  }

  if (current.trim()) {
    chunks.push(current.trim());
  }

  return chunks;
}

async function main() {
  const dataDir = path.join(process.cwd(), "data");
  const files = fs.readdirSync(dataDir).filter((f) => f.endsWith(".md"));

  if (files.length === 0) {
    console.error("No markdown files found in data/ directory.");
    process.exit(1);
  }

  const allChunks: { text: string; source: string }[] = [];

  for (const file of files) {
    const content = fs.readFileSync(path.join(dataDir, file), "utf-8");
    const chunks = chunkText(content);
    console.log(`  ${file}: ${chunks.length} chunks`);
    for (const chunk of chunks) {
      allChunks.push({ text: chunk, source: file });
    }
  }

  console.log(`\nEmbedding ${allChunks.length} chunks...`);

  const { embeddings } = await embedMany({
    model: embeddingModel,
    values: allChunks.map((c) => c.text),
  });

  const store: ChunkWithEmbedding[] = allChunks.map((chunk, i) => ({
    text: chunk.text,
    embedding: embeddings[i],
    source: chunk.source,
    index: i,
  }));

  saveStore(store);
  console.log(`\nStored ${store.length} chunks to vector.store.json`);
}

main().catch(console.error);
