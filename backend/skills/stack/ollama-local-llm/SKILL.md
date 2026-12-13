---
name: ollama-local-llm
description: Running and tuning local LLMs with Ollama: native API vs OpenAI-compatible API, context size, keep_alive, model choice for code and Hindi, streaming, prompt size and speed on CPU.
tags: ollama, llm, local, model, inference, prompt, context, qwen, llama, speed, latency
source: first-party (written for this app's stack; verify against your Ollama version)
---
# Ollama local models

## Two APIs
- Native: `POST /api/chat` (messages), `/api/generate` (prompt), `/api/embed` (embeddings), `GET /api/tags` (installed models), `GET /api/ps` (models loaded in memory). Streaming is newline-delimited JSON; the last line has `"done": true` and token counts (`prompt_eval_count`, `eval_count`, durations in nanoseconds).
- OpenAI-compatible: `/v1/chat/completions`. Convenient, but it cannot set the context window or keep_alive per request. Use the native API when those matter.

## Context window (num_ctx)
The default context is small (2048 to 4096 depending on version). Anything longer is silently cut off from the start, so a long system prompt or retrieved context can disappear without an error. Set `options.num_ctx` on the native API (or `OLLAMA_CONTEXT_LENGTH` on the server in recent versions) to cover prompt plus answer. A bigger context uses more memory and changing it between requests reloads the model, so pick one value per model and keep it.

## Speed on CPU
- Time to first token is dominated by reading the prompt. Every extra 1000 prompt tokens costs seconds on a CPU, so keep system prompts and retrieved text short and send only what the task needs.
- Keep the static part of the prompt first and identical between requests; Ollama reuses the cached prefix.
- `keep_alive` keeps the model in memory after a request (`"24h"`, or `-1` forever, `0` to unload). A cold load can take many seconds, so warm the model at startup by sending an empty request.
- Cap the answer with `options.num_predict`. Use temperature 0 to 0.2 for code and extraction.
- Small quantised models (3B to 8B, q4_K_M) are the practical choice on CPU. Flash attention (`OLLAMA_FLASH_ATTENTION=1`) and a quantised KV cache (`OLLAMA_KV_CACHE_TYPE=q8_0`) reduce memory.

## Choosing a model
- Code: a `*-coder` model (for example `qwen2.5-coder:7b`).
- General and Hindi/Hinglish: `qwen2.5:3b` or `qwen2.5:7b`; `llama3.2:3b` for small English tasks.
- Reasoning models may emit a thinking block; strip it from user-facing answers and allow more tokens.
- Embeddings: a dedicated embedding model (not a chat model).

## Structured output
Set `"format": "json"` or pass a JSON schema in `format` to get parseable output, and still validate it.

## Concurrency
By default one request per model runs at a time unless `OLLAMA_NUM_PARALLEL` is raised, and `OLLAMA_MAX_LOADED_MODELS` limits how many models stay loaded. Two different models can force swapping, which is slow; route by task rather than alternating.
