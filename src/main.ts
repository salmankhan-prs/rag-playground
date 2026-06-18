import { config } from "dotenv";
import { loadStore } from "./vector-store.js";
import { naiveRAG } from "./strategies/naive.js";
import { hydeRAG } from "./strategies/hyde.js";
import { fusionRAG } from "./strategies/fusion.js";
import { correctiveRAG } from "./strategies/corrective.js";
import { agenticRAG } from "./strategies/agentic.js";
import type { RAGStrategy } from "./types.js";

config();

const STRATEGIES: Record<string, RAGStrategy> = {
  naive: naiveRAG,
  hyde: hydeRAG,
  fusion: fusionRAG,
  corrective: correctiveRAG,
  agentic: agenticRAG,
};

async function main() {
  const args = process.argv.slice(2);
  const strategyFlag = args.find((a) => a.startsWith("--strategy="));
  const strategyName = strategyFlag?.split("=")[1] ?? "naive";
  const query = args.filter((a) => !a.startsWith("--")).join(" ");

  if (!query) {
    console.log(`Usage: pnpm query "your question" --strategy=naive|hyde|fusion|corrective|agentic`);
    console.log(`\nStrategies:`);
    console.log(`  naive       - Standard top-k similarity search`);
    console.log(`  hyde        - Hypothetical Document Embedding`);
    console.log(`  fusion      - Multi-query + Reciprocal Rank Fusion`);
    console.log(`  corrective  - Relevance scoring + web search fallback`);
    console.log(`  agentic     - Multi-step agent with tool calling`);
    process.exit(1);
  }

  const strategy = STRATEGIES[strategyName];
  if (!strategy) {
    console.error(`Unknown strategy: ${strategyName}`);
    console.error(`Available: ${Object.keys(STRATEGIES).join(", ")}`);
    process.exit(1);
  }

  const store = loadStore();
  console.log(`Strategy: ${strategyName} | Chunks in store: ${store.length}\n`);

  const result = await strategy(query, store);

  console.log(`Answer:\n${result.answer}\n`);
  console.log(`--- Metrics ---`);
  console.log(`Chunks retrieved: ${result.metrics.chunksRetrieved}`);
  console.log(`Retrieval loops:  ${result.metrics.retrievalLoops}`);
  console.log(`Fallback used:    ${result.metrics.fallbackUsed}`);
  console.log(`Time:             ${result.metrics.timeMs}ms`);

  if (result.retrievedChunks.length > 0) {
    console.log(`\n--- Retrieved Chunks ---`);
    for (const chunk of result.retrievedChunks) {
      console.log(`\n[sim: ${chunk.similarity.toFixed(3)}] ${chunk.text.slice(0, 150)}...`);
    }
  }
}

main().catch(console.error);
