import { config } from "dotenv";
import { loadStore } from "./vector-store.js";
import { naiveRAG } from "./strategies/naive.js";
import { hydeRAG } from "./strategies/hyde.js";
import { fusionRAG } from "./strategies/fusion.js";
import { correctiveRAG } from "./strategies/corrective.js";
import { agenticRAG } from "./strategies/agentic.js";
import type { StrategyResult } from "./types.js";

config();

const strategies = [
  { name: "Naive", fn: naiveRAG },
  { name: "HyDE", fn: hydeRAG },
  { name: "Fusion", fn: fusionRAG },
  { name: "Corrective", fn: correctiveRAG },
  { name: "Agentic", fn: agenticRAG },
];

function printResults(query: string, results: StrategyResult[]) {
  console.log("\n" + "=".repeat(80));
  console.log(`QUERY: "${query}"`);
  console.log("=".repeat(80));

  const header = [
    "Strategy".padEnd(18),
    "Chunks".padEnd(8),
    "Loops".padEnd(7),
    "Fallback".padEnd(10),
    "Time".padEnd(10),
  ].join("| ");
  const separator = "-".repeat(header.length + 5);

  console.log("\n" + header);
  console.log(separator);

  for (const r of results) {
    const row = [
      r.strategy.padEnd(18),
      String(r.metrics.chunksRetrieved).padEnd(8),
      String(r.metrics.retrievalLoops).padEnd(7),
      (r.metrics.fallbackUsed ? "Yes" : "No").padEnd(10),
      `${r.metrics.timeMs}ms`.padEnd(10),
    ].join("| ");
    console.log(row);
  }

  console.log(separator);
  console.log("\n--- Answers ---\n");

  for (const r of results) {
    console.log(`[${r.strategy}]`);
    console.log(r.answer.slice(0, 300) + (r.answer.length > 300 ? "..." : ""));
    console.log();
  }
}

async function main() {
  const query = process.argv[2];

  if (!query) {
    console.log("Usage: pnpm compare \"your question here\"");
    process.exit(1);
  }

  const store = loadStore();
  console.log(`Loaded ${store.length} chunks from vector store`);
  console.log(`Running all 5 strategies for: "${query}"\n`);

  const results: StrategyResult[] = [];

  for (const strategy of strategies) {
    process.stdout.write(`  Running ${strategy.name}...`);
    try {
      const result = await strategy.fn(query, store);
      results.push(result);
      console.log(` done (${result.metrics.timeMs}ms)`);
    } catch (err) {
      console.log(` FAILED: ${err instanceof Error ? err.message : err}`);
    }
  }

  printResults(query, results);
}

main().catch(console.error);
