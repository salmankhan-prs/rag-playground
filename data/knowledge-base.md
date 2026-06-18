# Large Language Models: Core Concepts and Techniques

## Transformer Architecture

The Transformer architecture was introduced in 2017 through the paper "Attention is All You Need" by Vaswani et al. at Google. It replaced recurrent neural networks (RNNs) as the dominant architecture for sequence modeling tasks. The key innovation is the self-attention mechanism, which allows the model to process all positions in a sequence simultaneously rather than sequentially.

A Transformer consists of an encoder and a decoder, each made of stacked layers. Each layer contains a multi-head self-attention sublayer followed by a feed-forward neural network. The encoder processes the input sequence and produces contextual representations, while the decoder generates the output sequence one token at a time, attending to both the encoder output and previously generated tokens.

Modern LLMs like GPT use only the decoder stack (decoder-only architecture), while models like BERT use only the encoder stack. The T5 model uses the full encoder-decoder structure. Decoder-only models are dominant for text generation because they naturally model the left-to-right generation process.

## Tokenization

Tokenization is the process of converting raw text into discrete units called tokens that the model can process. Common tokenization methods include Byte-Pair Encoding (BPE), WordPiece, and SentencePiece. GPT models use BPE through the tiktoken library.

A token can be a full word, a subword, or even a single character. For example, "unhappiness" might be split into ["un", "happiness"] or ["un", "happi", "ness"]. The model's vocabulary size determines how many unique tokens it recognizes — GPT-4 has approximately 200,000 tokens in its vocabulary.

Token count directly impacts cost and latency when using LLM APIs. Each API call is billed per token, covering both input (prompt) and output (completion) tokens. Models also have a maximum context window measured in tokens — for instance, GPT-4o supports up to 128,000 tokens.

## Embeddings and Vector Representations

Embeddings are dense vector representations of tokens or text. Each token is mapped to a high-dimensional vector (typically 768 to 4096 dimensions) that captures its semantic meaning. Words with similar meanings end up with similar vectors — "king" and "queen" will be closer in vector space than "king" and "bicycle".

Text embedding models like OpenAI's text-embedding-3-small convert entire passages into a single vector. These embeddings are fundamental to semantic search: by comparing the cosine similarity between a query embedding and document embeddings, you can find semantically relevant content regardless of exact keyword matches.

Embedding quality directly determines retrieval quality in RAG systems. Newer embedding models are trained with contrastive learning objectives that optimize for retrieval tasks, producing better separation between relevant and irrelevant content.

## Retrieval-Augmented Generation (RAG)

RAG is a technique that enhances LLM responses by injecting relevant external knowledge into the prompt at inference time. Instead of relying solely on the model's parametric knowledge (what it learned during training), RAG retrieves relevant documents from an external knowledge base and includes them as context.

The standard RAG pipeline has two phases. The indexing phase involves chunking documents into smaller segments, generating vector embeddings for each chunk, and storing them in a vector database. The retrieval phase involves embedding the user's query, performing similarity search against the vector store, retrieving the top-k most relevant chunks, and passing them as context to the LLM along with the original question.

RAG is preferred over fine-tuning when you need the model to access frequently changing information, proprietary data, or when you want to maintain source attribution. Fine-tuning is better when you need to change the model's behavior, tone, or format rather than its knowledge.

## Advanced RAG Techniques

### Query Rewriting and RAG Fusion

User queries are often vague or ambiguous. Query rewriting generates multiple reformulations of the original query to improve retrieval coverage. RAG Fusion takes this further: it generates several query variants, retrieves documents for each, and merges the results using Reciprocal Rank Fusion (RRF). RRF assigns scores based on rank position across multiple result lists — documents that consistently rank high across all queries get the best final scores.

### Hypothetical Document Embeddings (HyDE)

HyDE asks the LLM to generate a hypothetical answer to the query before retrieval. This hypothetical answer is then embedded and used as the search vector instead of the original query. The intuition is that the hypothetical answer will contain vocabulary and concepts closer to the actual documents, improving retrieval quality even when the original query is short or vague.

### Re-Ranking

After initial retrieval, a re-ranker model evaluates how well each retrieved chunk actually answers the query. This is typically a cross-encoder model that takes both the query and document as input and produces a relevance score. Re-ranking is more accurate than embedding-based similarity but slower, so it is applied as a second pass over a smaller candidate set.

### Corrective RAG (CRAG)

Corrective RAG adds a quality control step after retrieval. An evaluator (often the LLM itself) assesses whether the retrieved documents are actually relevant to the query. If the relevance score falls below a threshold, the system falls back to alternative retrieval methods — such as web search, broader database queries, or different chunking strategies. This prevents the model from generating answers based on irrelevant context.

### Self-RAG

Self-RAG enables the model to reflect on its own retrieval needs and generation quality. The model first decides whether retrieval is even necessary for a given query. If it retrieves documents, it evaluates their relevance. After generation, it critiques its own output for factual consistency with the retrieved context. This self-reflective loop reduces hallucination and unnecessary retrieval.

### Agentic RAG

Agentic RAG uses an LLM agent with tools to perform multi-step retrieval. Instead of a single retrieve-and-generate cycle, the agent can plan its approach, execute multiple retrieval queries, refine queries based on intermediate results, and decide when it has gathered sufficient context to answer. This is particularly effective for complex questions that require information from multiple sources or multi-hop reasoning.

## Fine-Tuning

Fine-tuning adapts a pre-trained model to a specific task or domain by continuing the training process on a smaller, targeted dataset. Full parameter fine-tuning updates all model weights but requires significant compute resources and risks catastrophic forgetting — the model may lose capabilities it had before fine-tuning.

Parameter-efficient methods like LoRA (Low-Rank Adaptation) address these issues by freezing the original model weights and injecting small trainable adapter matrices into specific layers. LoRA typically trains less than 1% of the total parameters while achieving performance close to full fine-tuning. QLoRA further reduces memory requirements by quantizing the base model to 4-bit precision.

## Post-Training: SFT, RLHF, and DPO

Post-training refers to the stages after initial pre-training that align the model with human preferences and make it useful as an assistant.

### Supervised Fine-Tuning (SFT)

SFT trains the model on curated instruction-response pairs. For example, given the instruction "Summarize this article in 3 bullet points," the model learns to produce a properly formatted summary. SFT data requires expert-written responses that serve as gold-standard examples. The quality of SFT data directly determines the model's instruction-following ability.

### Reinforcement Learning from Human Feedback (RLHF)

RLHF uses human preference data to further align the model. Human annotators compare pairs of model outputs and indicate which response is better. This preference data trains a reward model that predicts human preferences. The language model is then optimized using the PPO (Proximal Policy Optimization) algorithm to generate responses that score highly according to the reward model, while staying close to the SFT model to prevent reward hacking.

### Direct Preference Optimization (DPO)

DPO achieves similar results to RLHF but without training a separate reward model. It directly uses preference pairs (chosen vs. rejected responses) to optimize the language model. DPO is simpler to implement, more stable to train, and requires less compute than RLHF while achieving comparable alignment quality.

### RLAIF (RL from AI Feedback)

RLAIF replaces human annotators with an AI model for generating preference feedback. A strong model evaluates and ranks outputs from the model being trained. This scales the feedback process but may miss nuances that human annotators would catch.

## Evaluation and Benchmarks

LLM evaluation measures model capabilities across standardized tasks. SWE-Bench tests software engineering abilities by presenting real GitHub issues and measuring whether the model can generate correct patches. Terminal-Bench evaluates multi-step command-line task completion in containerized environments.

Evaluation harnesses are frameworks that automate the testing process. They define tasks with expected outcomes, run model outputs in sandboxed environments, verify correctness through automated test suites, and aggregate results into performance metrics. Living benchmarks evolve as models improve, continuously introducing harder tasks to prevent benchmark saturation.

Adversarial evaluation specifically targets model weaknesses through edge cases, ambiguous inputs, and scenarios designed to trigger failure modes like hallucination, reward hacking, or specification gaming.

## Agents and Tool Calling

An LLM agent combines a language model with the ability to take actions through tools. The agent operates in a loop: it receives a task, plans its approach, selects and calls appropriate tools, observes the results, and decides whether to take further action or provide a final answer.

Tool calling is the mechanism by which the model invokes external functions. The model receives descriptions of available tools (name, parameters, purpose) and generates structured function calls when it determines a tool is needed. Modern LLMs support native tool calling through their APIs, returning structured JSON that specifies which function to call and with what arguments.

The Model Context Protocol (MCP) standardizes how AI applications connect to external tools and data sources. An MCP server exposes tools with defined schemas, and any MCP client can discover and use those tools. This creates an interoperable ecosystem where tools built for one AI application work with any other MCP-compatible system.
