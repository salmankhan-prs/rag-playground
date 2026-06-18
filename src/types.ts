export interface ChunkWithEmbedding {
  text: string;
  embedding: number[];
  source: string;
  index: number;
}

export interface RetrievedChunk {
  text: string;
  similarity: number;
  source: string;
}

export interface StrategyResult {
  strategy: string;
  answer: string;
  retrievedChunks: RetrievedChunk[];
  metrics: {
    chunksRetrieved: number;
    fallbackUsed: boolean;
    retrievalLoops: number;
    timeMs: number;
  };
}

export type RAGStrategy = (
  query: string,
  store: ChunkWithEmbedding[],
) => Promise<StrategyResult>;
