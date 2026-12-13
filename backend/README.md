# Backend: private RAG API with free-AI fallback

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, much smaller
pip install -r requirements.txt
cp .env.example .env        # set MONGODB_URI, ADMIN_TOKEN, APP_SECRET_KEY
uvicorn app.main:app --reload --port 8000                # production: --workers 2, no --reload
```
Interactive docs: http://localhost:8000/docs (click **Authorize**, paste a key).

## How a question is answered

1. A follow-up is rewritten into a standalone question (only when there is history).
2. **Saved answer** (cache): only if the question means the same (≥ 0.97 similar *and* differs by filler words
   only, so "phone of Ravi" never returns Rahul's answer). Scoped per data group.
3. **Your data**: hybrid search (vectors + keywords, fused with RRF), optional re-ranker. IDs, phone numbers and
   emails in the question count as an exact match. A Hindi/Hinglish miss is retried once with an English rewrite.
4. If it matches well enough, an AI writes the answer **from those passages only**, streamed. It replies
   `NOT_FOUND` when the passages are irrelevant (never shown to the user) and we go to step 5.
5. **General AI** (if allowed): only the question is sent. If no AI is reachable at all, the best matching passages
   are returned instead of an error.

The match level is **measured automatically** from your data (`min_score_mode=auto`): unrelated questions in
English/Hindi/Hinglish set the noise floor, real passages set the signal, and the cut-off sits between. It is
re-measured when the data grows by 20%.

### Optional web answers

In Chat, enable **Search the web too** to retrieve public pages alongside internal records. Search uses
DuckDuckGo's HTML results; Unstructured extracts page content and Polars deduplicates result rows, with
BeautifulSoup/Python fallbacks if either library is unavailable. Web retrieval is opt-in per question, may be
slower, and sends the question to DuckDuckGo. Web citations include the original page URL. Fast search remains
database-only. All three libraries are included in the normal requirements.

## Who can call what

| Caller | How | Can |
|---|---|---|
| Admin (this UI) | `ADMIN_TOKEN` | everything |
| App key `rk_...` | created in Connect apps / `POST /keys` | its scopes, its data groups (namespaces), its rate limit |

Scopes: `chat` (chat + history), `search`, `ingest` (add/update/delete data). Wrong-key attempts are blocked per IP
after `AUTH_FAIL_LIMIT`/minute. Limits and provider cool-downs live in MongoDB, so they hold across workers.

## Endpoints

| Purpose | Endpoint | Who |
|---|---|---|
| Chat (JSON / SSE stream) | `POST /chat`, `POST /chat/stream` | chat |
| Chat history | `GET /conversations`, `GET/PATCH/DELETE /conversations/{id}` | chat |
| Search only | `POST /search` | search |
| Push records from your systems | `POST /records`, `POST /records/delete`, `DELETE /records/{collection}/{id}` | ingest |
| Text / file (pdf docx txt md html csv tsv xlsx json jsonl) | `POST /ingest/text`, `POST /ingest/file` | ingest |
| Job progress | `GET /jobs/{id}` | ingest |
| Browse / delete | `GET /documents`, `DELETE /documents/{id}`, `POST /documents/delete-source` | ingest |
| Data groups | `GET /namespaces` | search |
| Instant sync ping | `POST /sync/sources/{name}/notify` | ingest |
| MongoDB sources | `GET/POST /sync/sources`, `PATCH/DELETE /sync/sources/{name}`, `POST .../run` | admin |
| One-time collection import | `GET /databases`, `GET /collections`, `GET /collections/{name}/sample`, `POST /ingest/collection` | admin |
| AI providers | `/providers...` | admin |
| API keys | `GET/POST /keys`, `PATCH/DELETE /keys/{id}`, `POST /keys/{id}/rotate` | admin |
| Settings / calibration / status | `GET/PUT /settings`, `POST /settings/calibrate`, `GET /status` | admin |

Collection filters accept plain query operators only (`$eq $gt $in $regex $and $or` ...); `$where`, `$expr`,
`$function` and anything else that could run code are rejected.

## Scaling notes

- **Embedding** is batched (hundreds of chunks per call) and runs off the event loop, so questions stay fast during
  a bulk import. `EMBEDDING_BACKEND=onnx` is about 2x faster on CPU.
- **FlashRank** re-ranks database chunks and optional web pages before they reach the answer model. The default
`ms-marco-MultiBERT-L-12` model is multilingual; its model files download on first use. FlashRank runs on CPU
without PyTorch or Transformers and can be changed with `RERANKER_MODEL` (set it to `off` to disable).
- **Local vector index** is updated incrementally (no full reload after each import), stores vectors as compact
  binary in MongoDB, and filters by data group in memory. Worker processes stay in step through MongoDB.
  RAM ≈ chunks × 384 × 4 bytes (≈ 1.5 GB per million; `VECTOR_DTYPE=float16` halves it).
  Beyond a few million chunks use `VECTOR_BACKEND=atlas`.
- **Sync** prefers change streams (instant), then the `updated_field` (reads only changes), and runs a full
  reconcile scan only every 1-24 h to catch deletions. No record limit (`SYNC_MAX_RECORDS=0`).
- Background work (sync, re-embedding, calibration) runs on one worker at a time (a MongoDB lease lock).
- App collections use the `rag_` prefix so they never clash with your own collections (e.g. a `jobs` collection).


## Agent Skills registry (v2.5)

Agent Skills are discovered from `backend/skills/**/SKILL.md` and project-level `.agents/skills/**/SKILL.md`. The prompt loader ranks installed skill descriptions and instructions against the current request and injects up to five relevant packages, including resolved local skill dependencies. Gravitas remains explicitly included for coding tasks. The same prompt builder supports Ollama and cloud providers, with provider-specific context budgets. Skill instructions are bounded and treated as untrusted reference material; scripts in skill packages are not executed.

Skills can declare `dependencies` and `permissions` in frontmatter. Missing, disabled, ambiguous, or cyclic dependencies prevent the dependent skill from being selected. Permission names are denied by default until an admin explicitly grants a permission declared by that skill. `POST /agent-skills/{skill_id}/validate-tool` is a deny-by-default authorization and argument-size check only; the app does not yet have a model-callable tool executor, so it never executes a requested tool.

VoltAgent's `awesome-agent-skills` is a catalog/index of independently maintained skills, not a single bundle containing every skill implementation. See `skills/awesome-agent-skills/README.md` and `catalog.json`. Install a selected source package with `python scripts/install_agent_skill.py --repo https://github.com/OWNER/REPOSITORY.git --path path/to/skill --name local-name` (run from `backend/`).

Admin endpoints: `GET /agent-skills` and `GET /agent-skills/installed`.

## Optional AutoGen integration

AutoGen packages are isolated in `requirements-autogen.txt` rather than added to the default environment. Install them with `python -m pip install -r requirements-autogen.txt` from `backend/`. `POST /agents/autogen` runs three sequential agents using the highest-ranked eligible configured provider. It honors trusted-provider settings and provider rate limits. No tools or private knowledge-base context are given to the agents. AutoGen is archived upstream; this compatibility endpoint does not change `/chat`.


## Datasets and models (v2.6)

Open `/hub` for the management page. Import code and image datasets from Hugging Face and Kaggle into MongoDB, let the AI use
similar solved examples when writing code, export training files (Magicoder / chat / Alpaca / image folders), and download or
remove Ollama models. Details, limits and privacy rules: `docs/DATASETS_AND_MODELS.md`.

| Purpose | Endpoint | Who |
|---|---|---|
| Hub page | `GET /hub` (then the admin token) | admin |
| Datasets | `GET /datasets`, `GET /datasets/search`, `POST /datasets/preview`, `POST /datasets/import`, `GET /datasets/jobs`, `PATCH/DELETE /datasets/{id}`, `GET /datasets/{id}/export`, `POST /datasets/retrieve`, `PUT /datasets/credentials` | admin |
| Models | `GET /models/overview`, `GET /models/hf-search`, `POST /models/pull` (streams progress), `POST /models/use`, `DELETE /models/{name}` | admin |
| Self-learning | `GET /learn/status`, `GET /learn/candidates`, `POST /learn/candidates/{id}/approve`, `POST /learn/candidates/{id}/reject` | admin |
| Thumbs-up / down on an answer | `POST /learn/{learn_id}/vote` | chat |
