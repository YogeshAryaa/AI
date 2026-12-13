# Multilingual NLP + NLG Answer Engine (FastAPI · scikit-learn · Keras GRU + Bahdanau attention)

An **independent microservice** that sits behind your existing RAG app. Your RAG backend retrieves (and authorises)
chunks and `POST`s them here; this service returns a grounded, cited answer. It does **no** retrieval, ingestion or
vector search of its own. No PyTorch, no Transformers, no hosted/pretrained generative models: the GRU is trained
from scratch. CPU only, no CUDA.

```
RAG backend --chunks--> /v1/generate-answer
   language detect -> session memory -> intent (sklearn) -> query understanding -> evidence ranking (TF-IDF)
   -> extractive selection -> conflict check -> response plan -> GRU+attention realisation (optional)
   -> output validation -> final claim verification -> citations + confidence -> answer
```

## What was actually built and verified (honest status)

| Item | Status |
|---|---|
| All modules in the requested structure, real code, no placeholders | done |
| `pytest`: 43 tests (acceptance tests 1-10 included) | **43 passed** (Linux, Python 3.12, TF 2.22 CPU) |
| GRU encoder-decoder + Bahdanau attention (Keras), trained from scratch | trained; weights shipped as `artifacts/nlg/v1` |
| Deterministic no-model fallback | works (test 9) |
| Windows PowerShell scripts, Docker, Docker Compose | written, **not executed here** (build box is Linux) |
| Hugging Face loader (XQuAD/MLQA/TyDi/XNLI), Kaggle loader | written, **not executed here** (no HF access in the build environment). First run: `python -m training.load_hf_datasets --inspect` |
| Redis session store | code + automatic in-memory fallback tested; a live Redis server was **not** tested |

**Important limits you should know about**

* The shipped GRU (`nlg/v1`) is trained on **synthetic template data** (5.2k examples, balanced en/hi/hinglish). It learns
  *phrasing* (openers + verbatim evidence sentence), nothing more. Free-form paraphrasing needs real approved data
  (Kaggle FAQ/support data, approved feedback) and re-training.
* Generation is **delexicalised**: numbers/dates/names are replaced by slots (`[V1]`, `[E1]`) so the GRU can never invent a
  figure; originals are restored from the evidence. A strict validator (`strict_surface: true`) only accepts GRU text
  that reproduces the evidence wording exactly; anything else falls back to the deterministic composer
  (in my checks the GRU produced an `was`/`were` slip and it was correctly rejected).
* Verification is heuristic (token overlap, TF-IDF, numeric/unit/entity/negation checks). **It is not semantic
  entailment** and similarity scores are not proof.
* `confidence_score` is a documented heuristic (`0.4·relevance + 0.3·term-coverage + 0.3·claim-support`, halved on
  conflict). It is **not** a calibrated probability.
* Intent model: trained on a ~110-sentence seed set. Held-out macro-F1 on a 20 % split was 0.55 (en 0.82, hinglish 0.49,
  hi 0.19 — tiny samples, very noisy). High-precision rules + guards cover greetings/compare/summary cues. Add data to
  `data/processed/intent_extra.jsonl` and retrain before trusting it. Language support is **measured per language** (below),
  not assumed.
* Hinglish/Hindi query vs **English** evidence works through a small glossary (sales/बिक्री/bikri …), but the answer
  contains the evidence verbatim (English) — there is no translation.
* Entity matching is strict at sentence level: if the asked entity (e.g. "November") is not in the same sentence as the
  value, the service asks instead of answering. Safe, but sometimes conservative.
* Tenancy/permissions are **your RAG backend's job**: send only chunks the user may see. Sessions are keyed by
  `tenant_id + session_id`.

### Measured results (`python -m training.evaluate`, 24 grounded + 24 missing-evidence synthetic cases, 8 per language × 2)

| Metric | en | hinglish | hi |
|---|---|---|---|
| Grounded answer correct + cited | 0.875 | 1.00 | 1.00 |
| Evidence precision@1 (with 2 distractors) | 0.875 | 1.00 | 1.00 |
| Claim support / unsupported-claim rate | 1.0 / 0.0 | 1.0 / 0.0 | 1.0 / 0.0 |
| Numeric consistency, language consistency | 1.0 | 1.0 | 1.0 |
| Missing evidence handled (no invented value) | 1.0 | 1.0 | 1.0 |

Latency: mean ≈ 150 ms, p95 ≈ 290 ms per request incl. GRU greedy decode (build machine, CPU). Process RSS ≈ 850 MB with
TensorFlow loaded (far less when no GRU is active). **Re-measure on your own laptop** — your numbers will differ.
GRU training (22 epochs, batch 32, 5.2k rows) took ~3.5 min on the build machine; expect several times longer on an
8 GB laptop, and much longer at the spec's batch size 4. These cases are synthetic and easy: treat them as a regression
suite, not as proof of real-world accuracy. Human fluency rating is not automated: fill the generated
`data/evaluation/fluency_rating_sheet_*.csv`.

## Windows quick start (PowerShell, Python 3.10 or 3.11)

`tensorflow-cpu` publishes Windows wheels for cp310 and cp311 (checked on PyPI for 2.21/2.22), so no CUDA is needed.

```powershell
cd multilingual-nlp-nlg
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1     # venv + deps + .env
notepad .env                                                   # set SERVICE_API_KEY to a long random value
powershell -ExecutionPolicy Bypass -File scripts\run.ps1       # http://127.0.0.1:8080/docs
powershell -ExecutionPolicy Bypass -File examples\test_api.ps1 # smoke test
python -m pytest -q tests                                      # (venv active, from project root) 43 tests
```
Pre-trained artifacts are included, so it works immediately. Without the GRU it still answers (`generation_method`
shows `grounded_composer`).

**Run independent of VS Code + auto-restart:** `scripts\install_autostart.ps1` (admin) registers a startup task that
restarts the service every minute if it exits. Docker alternative: `docker compose up -d --build` (restart policy included).
**Optional Redis:** `docker run -d -p 6379:6379 redis:7-alpine`, then `REDIS_URL=redis://localhost:6379/0` in `.env`.
**Low RAM:** set `nlg.use_gru: false` in `configs/thresholds.yaml` (no TensorFlow load), `MAX_CONCURRENCY=1`, `TF_NUM_THREADS=1`.

## API

All endpoints except `/health` and `/ready` need header `X-API-Key`. The service **fails closed** if no key is set
(`AUTH_DISABLED=true` is for local development only). Errors use `{"error": {"code","message","request_id"}}` and never echo input.

| Endpoint | Purpose |
|---|---|
| `POST /v1/generate-answer` | request/response exactly as in the spec, plus `tenant_id`, `discrepancies`, `derived_values`, `warnings`, `language_selection_reason`, `confidence_method` |
| `POST /v1/feedback` | stores redacted feedback; always `pending` + `training_eligible:false` until a human approves. Verification data comes from the server-side turn record, never from the client |
| `GET /health`, `GET /ready` | liveness; readiness (session store + feedback DB) |
| `GET /v1/model-info`, `GET /v1/supported-languages` | active versions; languages |
| `DELETE /v1/session/{id}?tenant_id=` | delete session memory |

`answer_type`: `auto | direct | conversational | explanation | summary | comparison | bullet_list | step_by_step | numerical | clarifying_question | insufficient_evidence`.
Behaviour guarantees: missing entity → asks (never guesses); conflicting chunks → both values + both citations;
comparison difference is computed from the evidence figures and flagged in `derived_values`; instruction-like text in
chunks is ignored; chunk text is never logged (`LOG_CHUNK_TEXT=false`).
Limits: 1 MB body (Content-Length check), 50 chunks, 120 req/min per key (in-memory), request timeout, concurrency semaphore.

## Integrating with your existing RAG app

I do not know your RAG endpoint, auth or MongoDB schema, so nothing is guessed. `app/integration/rag_adapter.py` +
`configs/rag_adapter.yaml` map your chunk JSON to ours; see `examples/rag_backend_integration.py`. **Send me / fill in:**
(1) the JSON your retrieval returns per chunk (field names for id, text, source file, page, metadata);
(2) how your backend authenticates users and where permission filtering happens (it must happen *before* calling this service);
(3) how you identify user/tenant/session (we use `tenant_id` + `session_id`);
(4) whether the answer should be returned to your frontend as-is or merged into your response format.

## Training & continual learning (offline only — never inside an API request)

```powershell
pip install -r requirements-training.txt
powershell -ExecutionPolicy Bypass -File scripts\train_all.ps1      # or run the steps below
python -m training.prepare_data --n 6000
python -m training.load_hf_datasets --inspect                       # check real schemas first, then --accept-licenses
python -m training.load_kaggle_data --accept-license                # CSV/JSON mapped via configs/datasets.yaml
python -m training.clean_data data\interim\kaggle_unified.jsonl     # PII filter, dedupe, balance, unsupported-number filter
python -m training.train_intent --activate
python -m training.train_nlg --epochs 22 --batch-size 32           # writes artifacts\nlg\vN (NOT active)
python -m training.promote_model --component nlg --version vN      # evaluation gate; add --rollback to undo
python -m training.evaluate --label check
```
Dataset notes: XNLI is for a verification classifier only (never answer generation); TyDi QA has **no Hindi**; licenses
in `configs/datasets.yaml` are marked unreviewed — verify them (XNLI is partly non-commercial) before use. Hinglish has no
public dataset here: it needs your own/Kaggle/approved-feedback data.

Feedback loop: `/v1/feedback` → PII redaction + quality filter (a correction may only contain numbers present in the
verified evidence) → human approval `python -m app.learning.approval list|show|approve|reject <id>` →
`python -m training.continual_train` (exports approved items only, mixes balanced historical replay, trains a **new**
version, optionally `--promote` through the same gate). Full-model training + replay (no LoRA/PEFT). Nothing trains on raw conversations.

## Configuration
`configs/*.yaml` (thresholds, model size, training, languages, datasets) + `.env` (`SERVICE_API_KEY`, `REDIS_URL`, `CORS_ORIGINS`,
`REQUEST_TIMEOUT_SECONDS`, `MAX_CONCURRENCY`, `TF_NUM_THREADS`, `FEEDBACK_RETENTION_DAYS`, …). Model config follows the spec
baseline (emb 64, GRU 96/96, vocab ≤ 8000, in/out length 48, dropout 0.2, Adam 1e-3, clip 1.0, batch 4 default in
`training.yaml` — raise it for speed). Retention: `FeedbackStore.purge_expired()`.

## Troubleshooting
* **TensorFlow won't install:** use 64-bit Python **3.10/3.11** (`py -3.11 -m venv .venv`); `pip install --upgrade pip`; install the
  *Microsoft Visual C++ Redistributable 2015-2022*; avoid 32-bit Python and Python ≥ 3.12 on older TF pins.
* **Low RAM / OOM:** `use_gru: false`, `TF_NUM_THREADS=1`, smaller `--batch-size` for training, close other apps.
* **`ModuleNotFoundError: app`:** run from the project root with the venv active (or `set PYTHONPATH=.`).
* **Model not found / `gru_available:false` in `/v1/model-info`:** check `artifacts\manifests\active.json` and that `artifacts\nlg\<ver>\` has
  `model.weights.h5`, `vocab.json`, `config.json`; the service keeps answering via the composer.
* **Missing datasets:** run the loaders; `data\raw\kaggle` must contain your CSV/JSON files.
* **Redis unavailable:** automatic in-memory fallback (sessions lost on restart); check `/v1/model-info` → `session_store`.
* **Port in use:** `netstat -ano | findstr :8080` then `taskkill /PID <pid> /F`, or set `$env:PORT=8090`.
* **401/503:** wrong `X-API-Key` / `SERVICE_API_KEY` empty.

## Acceptance tests → test files
1 grounded, 2 missing evidence, 3 follow-up, 4 conflicts, 5 multilingual, 8 isolation → `tests/test_api.py`; 6 unsupported claim → `tests/test_generation.py` + `tests/test_evidence.py`;
7 feedback → `tests/test_feedback.py`; 9 no-model fallback → `tests/test_generation.py`; 10 CPU → no CUDA code path; measured RAM/latency above.
Not yet done (needed before calling it production-ready): load testing, a real labelled eval set from your documents, multi-process
rate limiting (use your gateway), TLS termination, and a live Redis/Docker run on your machine.
