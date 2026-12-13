# Version 2.7: learning from its own answers

- After a coding answer that passed the app's own checks (code parses, not cut off, no repair needed), the answer is kept as a
  *candidate*. Answers with anything that looks like a secret or personal data are never kept.
- An admin approves or rejects candidates in the Hub (**Learning** tab), optionally correcting the text first. Approved answers become
  records of the dataset `self-learned-<namespace>` and are offered as examples for similar questions; the dataset can be switched
  off, exported for fine-tuning or deleted like any other.
- `LEARN_MODE=auto` lets the person who asked approve with a thumbs-up (`POST /learn/{learn_id}/vote`; the chat's final `done` event
  carries `learn_id`). The frontend was not changed, so a thumbs-up button still has to be added to the chat screen.
- Private by design: learned examples go only to your own (trusted/local) AI, stay inside the namespace of the asker, and a key that
  reads several namespaces is skipped. Candidates expire after 60 days.

# Version 2.6: datasets and model management (Hugging Face, Kaggle, Ollama)

- **AI Hub page** at `/hub`: search and import datasets, switch them on/off, export training files, download and remove Ollama
  models, save Hugging Face / Kaggle tokens. Same features as the `/datasets` and `/models` admin API.
- **Datasets in MongoDB** (`rag_datasets`, `rag_dataset_items`, `rag_dataset_images`): Hugging Face through the dataset viewer
  (no `datasets` package), Kaggle through the official download (zip read in memory with size limits). Code/instruction sets
  (Magicoder OSS-Instruct and Evol-Instruct, Alpaca-style, chat-style), plain text pairs and image + caption sets.
  Column mapping is detected automatically (preview first); duplicates are skipped; imports run in the background with progress.
- **The AI learns from them, both ways.** At answer time: 1-2 solved tasks similar to a coding question are added to the prompt
  (strict relevance gate, per-model size budget, untrusted-text framing); image captions guide image prompts. For training:
  export Magicoder (`@@ Instruction / @@ Response`), chat or Alpaca JSONL, and image sets as `images/` + `metadata.jsonl`.
  Fine-tuning itself is not run by this app.
- **Privacy:** a dataset's examples go only to local/trusted AI (your Ollama) until you tick "allow online AI" for that dataset.
- **Model management:** list installed / running Ollama models, download with progress (library, `magicoder:7b`, or any
  `hf.co/owner/repo:quant` GGUF), remove, "answer first", search GGUF models on Hugging Face.
- **Image generation:** `IMAGE_PROVIDER` accepts `ollama` (Ollama's experimental image models via `/v1/images/generations`).
- Skill selection: body-only matches count only for code/reasoning questions (fixes a recruiter question pulling in a FastAPI skill).
- Database-aware code: collection fields written as `experience_years` now match "experience years" in a question.

# Version 2.5: faster local AI, smarter skills, safer code

- Ollama native API (context size, keep-alive, warm-up, streaming speed stats); prompts shaped per provider.
- Skill registry rewritten: BM25 with field weights, relevance gate, section-level excerpts under a per-model budget.
- Task classifier tuned for staffing/HR vs code; follow-up rewrite skipped when the question is already clear.
- Semantic cache held in memory (cross-worker invalidation); database field names given to local AI for code questions.
- Generated Python/JSON is syntax-checked (never executed) and repaired once; truncation is flagged.

# Version 2.2: task-aware intelligence routing

- Added task classification for coding, reasoning, creative and general requests.
- Added task-aware model selection across configured providers; configured priority remains the tie-breaker.
- Fast internal rewrite/condense tasks prefer fast model families.
- Strengthened coding, analysis and creative answer instructions.
- Improved RAG prompt-injection resistance and citation/conflict handling.
- Versioned answer cache so responses generated under older prompts are not reused.
- No model weights are changed; this is orchestration/prompt engineering, not fine-tuning.

# Version 2.1: files, Studio and your own AI

**Files from the chat**
- Ask for a PDF in plain words: "green theme mein leave policy ki PDF bana do", "iski PDF bana do", "poori chat ki PDF".
  6 PDF designs (classic, banner, minimal, sidebar, boxed, elegant), 1 or 2 colours named in English, Hinglish or Hindi.
- Ask for an image: "cartoon style mein office ki image banao", "laal aur sunehre rang mein logo". 12 styles, colours,
  shapes (poster, banner, story).
- Not happy? "koi aur", "3 design dikhao", "laal aur neela rang mein karo", "boxed design mein karo" remakes the last
  file. Each file keeps a recipe (content, colours, design) for this. Several designs come back side by side.
- Files are stored in MongoDB (`rag_files`), private to the API key that made them (`GET /files/{id}`).

**Your own AI first, online only as a backup**
- Own image AI on the server (Stable Diffusion Turbo via diffusers, `IMAGE_PROVIDER=local,pollinations`).
  Say "online" in the chat or choose it in Studio to use an online service instead.
- Own text AI: Ollama (Qwen 2.5 3B) as the first provider; Gemini and others stay optional backups.

**Studio (no AI at all)**
- Scan & read: text from PDFs, Word files and photos (OCR, English + Hindi), add it to your data in one click.
- Resume builder: reads an old resume into a form, 2 designs, any colour, optional photo.
- Poster maker: 6 colour themes, 4 sizes, left or centred layout, photo and logo, "Show me 4 designs". PNG + PDF.
- AI image: style, up to 3 colours, size, 1-4 designs, own AI or online.

# Version 2.0

**Connect your other systems**
- API keys per system (Connect apps tab, `/keys`): scopes, data groups (namespaces), own rate limit, rotate, switch off.
  Only hashes are stored. The admin token is now only for this UI.
- Data groups keep each system's data apart: a marketing key never sees staffing records, not even through the cache.
- Push API `/records` for instant updates from any system, plus `/sync/sources/{name}/notify` for MongoDB sources.

**Accuracy**
- Default embedding model is now multilingual (`intfloat/multilingual-e5-small`): Hindi and Hinglish questions find
  English records. Changing the model re-embeds existing data automatically.
- Match level is measured from your data (no more slider guessing). Manual mode still exists.
- Exact matching of IDs, phone numbers and emails; Hindi/Hinglish misses retried with an English rewrite;
  optional cross-encoder re-ranker; answers in the user's language; partial answers instead of guesses.
- Saved-answer cache can no longer return one person's answer for another person's question.

**Never stops**
- Grounded answers now stream (the first words appear at once, also on slow local Ollama).
- If every AI is down, the best matching records are returned instead of an error.
- Per-provider timeout (Ollama preset: 300 s). Cool-downs and rate limits are stored in MongoDB, shared by all workers.

**Big data**
- Bulk upload: several files at once; CSV, Excel, JSON, JSONL become one record per row; Word and HTML supported.
  Re-uploading a file updates it. Progress bars, background jobs stored in MongoDB.
- Batched embedding, incremental in-memory vector index (no full reload after every import), compact binary vectors,
  no 100k record cap.
- Sync: change streams (instant on Atlas/replica sets), `updated_field` incremental reads, other databases/servers,
  rare full scans only for deletions.

**History & security**
- Chat history saved per system and per end user (`user_id`); history sidebar in the UI.
- Safe MongoDB filters (allow-list of operators), secret-looking fields never indexed, upload size limit,
  security headers, brute-force blocking, `/docs` can be hidden, internal collections prefixed `rag_`.

**Deploy**
- The backend serves the built UI alongside the API.

Upgrading from 1.x: your data, providers and settings are kept. If your `.env` still says
`EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`, nothing is re-embedded; change it to `intfloat/multilingual-e5-small`
for Hindi/Hinglish and the app re-embeds in the background.


## 2.3.0 — Gravitas skill + CompVis Stable Diffusion option

- Added `backend/skills/gravitas/SKILL.md`, adapted from the six public Gravitas engineering invariants.
- Coding-task guidance now loads and injects the bundled skill into the model prompt. This is behavioral guidance, not OS-level enforcement or an autonomous filesystem/terminal agent.
- Added configurable classic Stable Diffusion sampling for `CompVis/stable-diffusion-v1-4` through the existing Diffusers integration.
- Kept SD-Turbo as the fast default; model-aware step/guidance settings now distinguish Turbo from classic SD.
- Added studio options reporting for the configured local image model and sampling settings.
- Added tests for Gravitas prompt injection and image sampling configuration.

## 2.4.0 — VoltAgent Awesome Agent Skills integration

- Added a local searchable catalog referencing selected skills from VoltAgent's Awesome Agent Skills directory (the upstream project is an index of independently maintained skills, not a single bundled skill package).
- Added a skill registry that discovers installed `SKILL.md` packages, ranks them against each request, and injects at most three relevant skills within a prompt-size budget.
- Preserved the Gravitas engineering skill for coding tasks.
- Added admin endpoints `GET /agent-skills` and `GET /agent-skills/installed`.
- Added a GitHub-only skill installer. It accepts HTTPS GitHub repositories, installs one selected skill directory, rejects symlinks, skips common secret files, and enforces file/size limits. Skill scripts are never executed by the application.
- Third-party skills remain disabled until individually installed; review their instructions and licenses before use.
