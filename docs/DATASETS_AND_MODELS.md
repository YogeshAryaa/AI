# Datasets and models (v2.6)

Open **`/hub`** on your server (for example http://localhost:8000/hub) and enter the admin token. Everything on the page is also
available as an admin API (`/datasets...`, `/models...`, see `/docs`).

## 1. Connect

| What | Where |
|---|---|
| Ollama | Providers > preset Ollama (`http://localhost:11434/v1`), mark it **trusted**. Then `POST /providers/{id}/ollama-detect` with `{"apply": true}` picks the installed models. |
| Hugging Face | Optional token (public datasets work without). Hub > Credentials, or `HF_TOKEN`. |
| Kaggle | Username + API key, or a `KGAT_` token. Hub > Credentials, or `KAGGLE_USERNAME` / `KAGGLE_KEY` / `KAGGLE_API_TOKEN`. |

Tokens saved in the Hub are encrypted (`APP_SECRET_KEY`) in MongoDB and never shown again.

## 2. Models (Ollama)

Hub > Models: installed and running models, **Download** with progress, **Answer first** (moves the model to the front of that
provider's list), **Remove**. Recommended list for code: `qwen2.5-coder:3b` (fast on CPU), `qwen2.5-coder:7b`, and
`magicoder:7b` (the Magicoder-S model from https://github.com/ise-uiuc/magicoder). Any GGUF repo on Hugging Face can be pulled as
`hf.co/owner/repo:Q4_K_M`; the Hub searches them for you. Pulls are limited to the Ollama library and `hf.co`.

Machine tuning is done on the Ollama side (not by this app): `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`,
`OLLAMA_NUM_PARALLEL` and `OLLAMA_MAX_LOADED_MODELS` suit your RAM.

## 3. Datasets

Hub > Datasets: search, **Preview** (configs, columns, sample rows, guessed mapping), **Import** (max records, kind, namespace).

* Hugging Face: read through the dataset viewer API, 100 rows per request. Only datasets with a parquet export are readable.
* Kaggle: the dataset zip is downloaded (limit `DATASET_MAX_MB`) and read in memory: tables with instruction/response columns
  (csv, tsv, json, jsonl) and image files (labelled by a table column that names the file, else by folder name).
* Stored in MongoDB: `rag_datasets` (catalogue), `rag_dataset_items`, `rag_dataset_images`. Re-importing skips duplicates.
* Suggested sets: GSM8K and Natural Questions Open QA (question-answer examples), Magicoder OSS-Instruct 75K and Evol-Instruct 110K (code), and a small captioned image set to try images.

GSM8K (`openai/gsm8k`) is available in Hub > Datasets > Suggestions. Preview the `main` config and import the **train** split to provide relevant math examples at answer time and export JSONL for fine-tuning elsewhere. Keep the `test` split separate for evaluation; training on it would contaminate evaluation. The app reads Hugging Face dataset viewer rows in bounded pages and stores imported examples in MongoDB; it does not execute `pandas.read_parquet` or train model weights. The dataset's answer cells include reasoning and a final answer, which are kept as the response. Check the Hugging Face dataset card for current licence and usage terms.

Natural Questions Open QA is available in Hub > Datasets > Suggestions as `google-research-datasets/nq_open`. Preview it, choose the `train` split, and import the desired number of rows (up to the configured dataset limit). Its `answer` values are lists; import joins the answers into one response. The dataset is licensed CC-BY-SA-3.0. These are question-answer pairs without Wikipedia passages. They can be exported for training, but the app does not currently run a retrieval benchmark or use these examples to answer ordinary chat questions directly. They cannot measure passage retrieval recall or ranking quality without the source passages.

**Check each dataset's licence.** It is saved with the dataset and shown in the Hub. The Magicoder datasets contain text written by
OpenAI models; review OpenAI's terms before training or redistributing a model built from them.

## 4. How the AI learns from a dataset

**At answer time (works immediately, no training).** For a coding question the app looks for solved tasks in your *code* datasets
that really match: at least two meaningful words in common and a third of the question's words, same programming language if one is
named. At most `DATASET_EXAMPLES_COUNT` (default 2) are added, trimmed to the model: about 1.2k characters for a 3B model, 2.5k for
7B. An example is never cut in half; if none fits, none is sent. Example text is wrapped as untrusted reference material.
For image requests, captions of similar pictures help the AI write the image prompt.
`POST /datasets/retrieve` and the Hub's "Test what the AI would see" show exactly what would be added.

**Training files (you train elsewhere).** Dataset > `magicoder` (the `@@ Instruction` / `@@ Response` template), `chat`
(`messages`, for TRL / Unsloth / OpenAI-style tools) or `alpaca` JSONL. Image datasets export a zip with `images/` and
`metadata.jsonl` (`file_name`, `text`), the layout used by Hugging Face `imagefolder` and the diffusers text-to-image
fine-tuning scripts. This app does not run training. A trained model can come back through Ollama (GGUF) and be added in Models.

## 5. Privacy

A dataset is **private to your own AI by default**: its examples are sent only to providers marked trusted/local. Tick
"allow online AI" on a dataset (or `PATCH /datasets/{id}` `{"external_ok": true}`) to let online providers see its examples.
Datasets belong to a namespace; an API key only gets examples from namespaces it may read.

## 6. Image generation with Ollama

Ollama's own image generation is experimental (at the time of writing macOS only). Pull `x/z-image-turbo` in Models, then set
`IMAGE_PROVIDER=ollama,local,pollinations`. The app calls Ollama's OpenAI-compatible `/v1/images/generations` on the Ollama server
configured under Providers. If it is not available the next provider in the list is used.


## 7. Learning from its own answers (v2.7)

Model weights do not change inside this app. What learns is the app around the model: good answers are remembered and offered as
examples next time, and can be exported to fine-tune a model later.

1. After a coding answer the app already checked (the code parses, the answer was not cut off, no repair was needed) it keeps a
   *candidate*. Anything that looks like a secret, key, connection string, e-mail address or phone number keeps it out.
2. **Hub > Learning** lists candidates. You can edit the answer, then **Approve** or **Reject**. (`LEARN_MODE=review`, the default.)
   With `LEARN_MODE=auto` the person who asked can approve with `POST /learn/{learn_id}/vote` (`{"vote":"up"}`); the final `done` event
   of a chat answer carries `learn_id`. Answers that use your database's field names always wait for an admin. `LEARN_MODE=off` keeps nothing.
3. Approved answers go into the dataset `self-learned-<namespace>` (Datasets tab): used as examples by the same strict relevance gate,
   private to your own AI, exportable (`chat` / `magicoder` / `alpaca`) and deletable.

Why a person decides: a model that trains on its own unchecked output repeats and strengthens its own mistakes; the syntax check only
proves the code parses, not that the answer was right. Learned examples help for tasks like ones you approved; they do not make the
model generally smarter. The chat screen has no thumbs-up button yet (the frontend was not changed).
