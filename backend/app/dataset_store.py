"""Datasets in MongoDB: import from Hugging Face / Kaggle, keep, search, export.

Collections (all "rag_" so they never clash with your own data and stay hidden from the Sync screen):
  rag_datasets         one document per imported dataset: where it came from, licence, switches, counts
  rag_dataset_items    one document per record: {dataset, kind, lang, instruction, response, caption, image_id, h, n}
  rag_dataset_images   the pictures of image datasets: {_id, dataset, data, mime, w, h, bytes}

How the AI learns from them (both, as asked):
  1. at answer time: examples_for() finds 1-2 solved tasks similar to a coding question and the chat adds them to the prompt
     (works immediately, no training, any Ollama model); captions_for() does the same for image prompts;
  2. for fine-tuning: iter_export() / build_image_zip() write training files (Magicoder, chat, Alpaca JSONL; image + metadata.jsonl).

Privacy: a dataset is `external_ok=False` by default, which means its examples go only to local/trusted providers (your own
Ollama), never to an online AI service, until an admin switches that on for that dataset.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import tempfile
import time
import uuid
import zipfile
from typing import AsyncIterator

from . import dataset_formats as fmt
from . import hub_clients as hub
from . import jobs
from .config import cfg
from .db import db, utcnow
from .knowledge import DEFAULT_NS, clean_ns, keyword_query
from .security import decrypt, encrypt, mask

log = logging.getLogger("rag.datasets")

BATCH = 100
IMAGE_CONCURRENCY = 8
PRESETS = [
    {"source": "hf", "ref": "openai/gsm8k", "kind": "text", "title": "GSM8K (grade-school math)",
     "note": "Math question/answer examples. Import the train split for answer-time examples and fine-tuning; keep test for evaluation only. Check the dataset card and licence before training."},
    {"source": "hf", "ref": "google-research-datasets/nq_open", "kind": "text",
     "title": "Natural Questions Open QA (train)", "license": "cc-by-sa-3.0",
     "note": "English open-domain question-answer pairs from Google Research. The answer field is a list and is normalized on import. "
             "Use the train split for examples; the dataset has no source passages, so it is not a passage-retrieval benchmark."},
    {"source": "hf", "ref": "ise-uiuc/Magicoder-OSS-Instruct-75K", "kind": "code", "title": "Magicoder OSS-Instruct 75K",
     "note": "75K coding tasks written by an AI from real open-source snippets (fields lang, problem, solution). "
             "Made with OpenAI model output: check OpenAI's terms before training a model for commercial use."},
    {"source": "hf", "ref": "ise-uiuc/Magicoder-Evol-Instruct-110K", "kind": "code", "title": "Magicoder Evol-Instruct 110K",
     "note": "110K harder coding tasks (instruction, response). Same terms note as above."},
    {"source": "hf", "ref": "lambdalabs/pokemon-blip-captions", "kind": "image", "title": "Pokemon BLIP captions (images)",
     "note": "Small captioned image set (~830 pictures): a quick way to try image datasets end to end. Check its licence before commercial use."},
]
_text_index_ready = False


# --------------------------------------------------------------------------- setup
async def ensure_indexes() -> None:
    global _text_index_ready
    if _text_index_ready:
        return
    items = db.rag_dataset_items
    await items.create_index([("dataset", 1), ("h", 1)], unique=True, name="ds_dedupe")
    await items.create_index([("dataset", 1), ("n", 1)], name="ds_order")
    await items.create_index([("instruction", "text"), ("caption", "text")], name="ds_text", default_language="none")
    await db.rag_dataset_images.create_index("dataset", name="ds_images")
    _text_index_ready = True


# --------------------------------------------------------------------------- credentials
_CRED_ID = "datasets_credentials"


async def get_creds() -> hub.Creds:
    """Saved (encrypted) credentials first, then the .env values."""
    d = await db.settings.find_one({"_id": _CRED_ID}) or {}

    def pick(enc_key: str, env: str) -> str:
        return decrypt(d[enc_key]) if d.get(enc_key) else env

    return hub.Creds(hf_token=pick("hf_token_enc", cfg.hf_token), kaggle_username=d.get("kaggle_username") or cfg.kaggle_username,
                     kaggle_key=pick("kaggle_key_enc", cfg.kaggle_key), kaggle_token=pick("kaggle_token_enc", cfg.kaggle_api_token))


async def save_creds(hf_token: str | None = None, kaggle_username: str | None = None, kaggle_key: str | None = None,
                     kaggle_token: str | None = None) -> None:
    """None = leave as is, "" = remove, text = save (encrypted)."""
    sets, unsets = {}, {}
    for field, value, enc in (("hf_token", hf_token, True), ("kaggle_key", kaggle_key, True), ("kaggle_token", kaggle_token, True),
                              ("kaggle_username", kaggle_username, False)):
        if value is None:
            continue
        name = f"{field}_enc" if enc else field
        value = value.strip()
        if value:
            sets[name] = encrypt(value) if enc else value
        else:
            unsets[name] = ""
    if sets:
        await db.settings.update_one({"_id": _CRED_ID}, {"$set": sets}, upsert=True)
    if unsets:
        await db.settings.update_one({"_id": _CRED_ID}, {"$unset": unsets})


async def cred_status() -> dict:
    d = await db.settings.find_one({"_id": _CRED_ID}) or {}
    c = await get_creds()

    def src(saved: bool, env: str) -> str:
        return "saved" if saved else ("env" if env else "")

    return {
        "huggingface": {"configured": bool(c.hf_token), "source": src(bool(d.get("hf_token_enc")), cfg.hf_token),
                        "hint": mask(c.hf_token), "note": "Optional: public datasets work without a token."},
        "kaggle": {"configured": c.kaggle_ok, "username": c.kaggle_username,
                   "source": src(bool(d.get("kaggle_key_enc") or d.get("kaggle_token_enc")), cfg.kaggle_key or cfg.kaggle_api_token),
                   "hint": mask(c.kaggle_token or c.kaggle_key), "note": "Required: username + API key, or a KGAT_ token."},
    }


# --------------------------------------------------------------------------- catalog
def make_id(source: str, ref: str, config: str | None, split: str | None) -> str:
    base = "-".join(re.sub(r"[^a-z0-9]+", "-", x.lower()).strip("-") for x in (source, ref, config or "", split or "") if x)
    return base if len(base) <= 90 else base[:80] + "-" + hashlib.sha1(base.encode()).hexdigest()[:8]


def _public(d: dict) -> dict:
    out = {**d, "id": d["_id"]}
    out.pop("_id", None)
    return out


_active_cache: dict = {"t": 0.0, "docs": []}


def forget_active() -> None:
    _active_cache["t"] = 0.0


async def _active(kinds: tuple[str, ...]) -> list[dict]:
    """Enabled, non-empty datasets (cached for 5 s, so a question costs nothing when none are imported)."""
    now = time.monotonic()
    if now - _active_cache["t"] > 5:
        _active_cache["docs"] = await db.rag_datasets.find({"enabled": True, "item_count": {"$gt": 0}}).to_list(300)
        _active_cache["t"] = now
    return [d for d in _active_cache["docs"] if d.get("kind") in kinds]


async def list_datasets() -> list[dict]:
    docs = await db.rag_datasets.find({}).sort("created_at", -1).to_list(500)
    return [_public(d) for d in docs]


async def get_dataset(ds_id: str) -> dict | None:
    d = await db.rag_datasets.find_one({"_id": ds_id})
    return _public(d) if d else None


async def patch_dataset(ds_id: str, patch: dict) -> dict | None:
    allowed = {k: v for k, v in patch.items() if k in ("enabled", "external_ok", "namespace", "title", "license") and v is not None}
    if "namespace" in allowed:
        allowed["namespace"] = clean_ns(allowed["namespace"])
    if allowed:
        await db.rag_datasets.update_one({"_id": ds_id}, {"$set": {**allowed, "updated_at": utcnow()}})
        if "namespace" in allowed:
            await db.rag_dataset_items.update_many({"dataset": ds_id}, {"$set": {"ns": allowed["namespace"]}})
    forget_active()
    return await get_dataset(ds_id)


async def delete_dataset(ds_id: str) -> bool:
    res = await db.rag_datasets.delete_one({"_id": ds_id})
    if not res.deleted_count:
        return False
    await db.rag_dataset_items.delete_many({"dataset": ds_id})
    await db.rag_dataset_images.delete_many({"dataset": ds_id})
    forget_active()
    return True


async def _recount(ds_id: str) -> None:
    n = await db.rag_dataset_items.count_documents({"dataset": ds_id})
    imgs = await db.rag_dataset_images.count_documents({"dataset": ds_id})
    await db.rag_datasets.update_one({"_id": ds_id}, {"$set": {"item_count": n, "image_count": imgs, "updated_at": utcnow()}})
    forget_active()


# --------------------------------------------------------------------------- import
async def start_import(spec: dict, owner: str) -> dict:
    """Validate, register the dataset and start the background import. Returns the job. Raises ValueError for bad input."""
    source = spec.get("source")
    ref = (spec.get("ref") or "").strip()
    if source == "hf":
        if not hub.valid_hf_id(ref):
            raise ValueError("not a valid Hugging Face dataset name (use owner/name)")
        for k in ("config", "split"):
            if spec.get(k) and not hub.valid_name(spec[k]):
                raise ValueError(f"invalid {k} name")
    elif source == "kaggle":
        ref = ref.lower()
        if not hub.valid_kaggle_ref(ref):
            raise ValueError("not a valid Kaggle dataset (use owner/dataset-name)")
    else:
        raise ValueError("source must be 'hf' or 'kaggle'")
    ns = clean_ns(spec.get("namespace") or DEFAULT_NS)
    max_items = max(1, min(int(spec.get("max_items") or 5000), cfg.dataset_max_items))
    kind = spec.get("kind")
    if kind not in (None, "code", "text", "image"):
        raise ValueError("kind must be code, text or image")
    mapping = spec.get("mapping")
    ds_id = make_id(source, ref, spec.get("config"), spec.get("split"))

    # a job whose server died stays "running" in the database: only a recently updated one counts
    if await db.rag_jobs.find_one({"kind": "dataset_import", "dataset": ds_id, "status": "running",
                                   "updated_at": {"$gt": utcnow() - jobs.STALE_AFTER}}):
        raise ValueError("this dataset is already being imported")

    existing = await db.rag_datasets.find_one({"_id": ds_id})
    now = utcnow()
    base = {"source": source, "ref": ref, "config": spec.get("config"), "split": spec.get("split"), "namespace": ns,
            "title": spec.get("title") or ref, "license": spec.get("license") or "", "updated_at": now, "status": "importing"}
    if kind:
        base["kind"] = kind
    if mapping:
        base["mapping"] = mapping
    if "external_ok" in spec and spec["external_ok"] is not None:
        base["external_ok"] = bool(spec["external_ok"])
    if existing:
        await db.rag_datasets.update_one({"_id": ds_id}, {"$set": base})
    else:
        await db.rag_datasets.insert_one({"_id": ds_id, "enabled": True, "external_ok": False, "item_count": 0, "image_count": 0,
                                          "kind": kind or "text", "created_at": now, **base})
    forget_active()
    job = await jobs.create("dataset_import", owner, dataset=ds_id, source=source, ref=ref, total=max_items)
    run_spec = {**spec, "ref": ref, "max_items": max_items, "kind": kind, "mapping": mapping, "namespace": ns}
    jobs.spawn(job["id"], _run(job["id"], ds_id, run_spec))
    return {**job, "dataset": ds_id}


async def _cancelled(job_id: str) -> bool:
    j = await db.rag_jobs.find_one({"_id": job_id}) or {}
    return bool(j.get("cancel"))


async def cancel_job(job_id: str) -> bool:
    res = await db.rag_jobs.update_one({"_id": job_id, "kind": "dataset_import"}, {"$set": {"cancel": True}})
    return bool(getattr(res, "matched_count", 0))


async def _heartbeat(job_id: str) -> None:
    """A long download writes no progress; without this the job would look interrupted after 10 minutes."""
    while True:
        await asyncio.sleep(60)
        await jobs.update(job_id, status="running")


async def _run(job_id: str, ds_id: str, spec: dict) -> None:
    await ensure_indexes()
    creds = await get_creds()
    beat = asyncio.create_task(_heartbeat(job_id))
    try:
        if spec["source"] == "hf":
            await _run_hf(job_id, ds_id, spec, creds)
        else:
            await _run_kaggle(job_id, ds_id, spec, creds)
        await db.rag_datasets.update_one({"_id": ds_id}, {"$set": {"status": "ready", "error": None}})
    except Exception as e:
        msg = str(e) if isinstance(e, (hub.HubError, ValueError)) else f"{type(e).__name__}: {e}"
        await db.rag_datasets.update_one({"_id": ds_id}, {"$set": {"status": "failed", "error": msg[:400]}})
        raise
    finally:
        beat.cancel()
        await _recount(ds_id)


def _pick_split(splits: list[dict], config: str | None, split: str | None) -> tuple[str, str]:
    cfgs = [s for s in splits if not config or s["config"] == config]
    if not cfgs:
        raise ValueError(f"config '{config}' not found; available: {', '.join(sorted({s['config'] for s in splits}))}")
    want = split or ("train" if any(s["split"] == "train" for s in cfgs) else cfgs[0]["split"])
    chosen = next((s for s in cfgs if s["split"] == want), None)
    if not chosen:
        raise ValueError(f"split '{want}' not found; available: {', '.join(sorted({s['split'] for s in cfgs}))}")
    return chosen["config"], chosen["split"]


async def _run_hf(job_id: str, ds_id: str, spec: dict, creds: hub.Creds) -> None:
    ref, max_items = spec["ref"], spec["max_items"]
    info = await _hf_license(ref, creds)
    if info and not spec.get("license"):
        await db.rag_datasets.update_one({"_id": ds_id}, {"$set": {"license": info}})
    splits = await hub.hf_splits(ref, creds)
    config, split = _pick_split(splits, spec.get("config"), spec.get("split"))
    await db.rag_datasets.update_one({"_id": ds_id}, {"$set": {"config": config, "split": split}})
    mapping = spec.get("mapping")
    offset, seen, counter = 0, 0, await db.rag_dataset_items.count_documents({"dataset": ds_id})
    sem = asyncio.Semaphore(IMAGE_CONCURRENCY)
    max_img = cfg.dataset_image_max_mb * 1024 * 1024

    async def picture(row: dict) -> bytes | None:
        r = fmt.image_ref(row.get(mapping["image"]))
        if not r:
            return None
        if r[0] == "bytes":
            data = r[1]
        elif r[0] == "url":
            async with sem:
                data = await hub.hf_image(r[1], max_img)
        else:
            return None
        return data if fmt.sniff_image(data) else None

    while seen < max_items:
        if await _cancelled(job_id):
            return
        page = await hub.hf_rows(ref, config, split, offset, min(hub.PAGE, max_items - seen), creds)
        rows = [r.get("row") or {} for r in page["rows"]]
        if not rows:
            break
        if mapping is None:
            cols = [f.get("name", "") for f in page["features"]]
            mapping = fmt.detect_mapping(cols, rows, hub.feature_types(page["features"]))
            if not mapping:
                raise ValueError("could not tell which columns hold the task and the answer. Open Preview, check the columns "
                                 "and import again with a mapping.")
            if spec.get("kind"):
                mapping = {**mapping, "kind": spec["kind"]}
            problem = fmt.check_mapping(mapping, cols)
            if problem:
                raise ValueError(problem)
        await db.rag_datasets.update_one({"_id": ds_id}, {"$set": {"mapping": mapping, "kind": mapping["kind"]}})
        total = page.get("num_rows_total")
        if total:
            await jobs.update(job_id, total=min(total, max_items))

        pairs: list[tuple[dict, bytes | None]] = []
        failed = skipped = 0
        pictures = []
        if mapping["kind"] == "image":
            pictures = await asyncio.gather(*(picture(r) for r in rows), return_exceptions=True)
        for i, r in enumerate(rows):
            item = fmt.row_to_item(r, mapping)
            if item is None:
                skipped += 1
                continue
            img = None
            if mapping["kind"] == "image":
                img = pictures[i]
                if isinstance(img, Exception) or img is None:
                    failed += 1
                    continue
            pairs.append((item, img))
        stored, dup = await _store(ds_id, spec["namespace"], pairs, counter)
        counter += stored
        await jobs.progress(job_id, processed=stored, skipped=skipped + dup, failed=failed)
        offset += len(rows)
        seen += len(rows)
        if total is not None and offset >= total:
            break


async def _hf_license(ref: str, creds: hub.Creds) -> str:
    try:
        found = await hub.hf_search("datasets", ref.split("/")[-1], creds, limit=10)
    except hub.HubError:
        return ""
    hit = next((d for d in found if d["id"].lower() == ref.lower()), None)
    return hit["license"] if hit else ""


async def _run_kaggle(job_id: str, ds_id: str, spec: dict, creds: hub.Creds) -> None:
    ref, max_items = spec["ref"], spec["max_items"]
    try:
        meta = await hub.kaggle_view(ref, creds)
        if meta.get("license") and not spec.get("license"):
            await db.rag_datasets.update_one({"_id": ds_id}, {"$set": {"license": meta["license"]}})
    except hub.HubError as e:
        if e.status in (401, 403):
            raise
    limits = fmt.ZipLimits(max_image_bytes=cfg.dataset_image_max_mb * 1024 * 1024)
    counter = await db.rag_dataset_items.count_documents({"dataset": ds_id})
    with tempfile.TemporaryFile() as tmp:
        await hub.kaggle_download(ref, creds, tmp, cfg.dataset_max_mb * 1024 * 1024)
        tmp.seek(0)
        gen = fmt.iter_zip(tmp, limits, spec.get("mapping"), max_items)

        def take(n: int) -> list:
            out = []
            for pair in gen:
                out.append(pair)
                if len(out) >= n:
                    break
            return out

        kind_seen = None
        while True:
            if await _cancelled(job_id):
                return
            batch = await asyncio.to_thread(take, BATCH)
            if not batch:
                break
            if spec.get("kind") and spec["kind"] != "image":
                for it, _ in batch:
                    if it["kind"] != "image":
                        it["kind"] = spec["kind"]
            kind_seen = kind_seen or batch[0][0]["kind"]
            stored, dup = await _store(ds_id, spec["namespace"], batch, counter)
            counter += stored
            await jobs.progress(job_id, processed=stored, skipped=dup)
    if kind_seen:
        await db.rag_datasets.update_one({"_id": ds_id}, {"$set": {"kind": kind_seen}})


async def _store(ds_id: str, ns: str, pairs: list[tuple[dict, bytes | None]], start_n: int) -> tuple[int, int]:
    """Insert records, skipping ones already stored. Returns (stored, duplicates)."""
    if not pairs:
        return 0, 0
    hashes = [fmt.item_hash(it, img) for it, img in pairs]
    have = {d["h"] async for d in db.rag_dataset_items.find({"dataset": ds_id, "h": {"$in": hashes}}, {"h": 1})}
    docs, images, seen = [], [], set()
    for (item, img), h in zip(pairs, hashes):
        if h in have or h in seen:
            continue
        seen.add(h)
        doc = {"dataset": ds_id, "ns": ns, "h": h, "n": start_n + len(docs), **{k: v for k, v in item.items() if v not in (None, "")}}
        if img:
            mime = fmt.sniff_image(img)
            if not mime:
                continue
            w, hgt = fmt.image_size(img)
            image_id = uuid.uuid4().hex
            doc["image_id"] = image_id
            images.append({"_id": image_id, "dataset": ds_id, "data": img, "mime": mime, "w": w, "h": hgt, "bytes": len(img)})
        docs.append(doc)
    if images:
        await db.rag_dataset_images.insert_many(images, ordered=False)
    if docs:
        try:
            await db.rag_dataset_items.insert_many(docs, ordered=False)
        except Exception as e:   # a concurrent import stored the same record first: the unique index rejected it
            if "E11000" not in str(e) and "BulkWriteError" not in type(e).__name__:
                raise
    return len(docs), len(pairs) - len(docs)


# --------------------------------------------------------------------------- reading
async def list_items(ds_id: str, skip: int = 0, limit: int = 20) -> list[dict]:
    cur = db.rag_dataset_items.find({"dataset": ds_id}).sort("n", 1).skip(max(0, skip)).limit(max(1, min(limit, 100)))
    out = []
    for d in await cur.to_list(limit):
        out.append({"id": str(d["_id"]), "kind": d.get("kind"), "lang": d.get("lang"), "image_id": d.get("image_id"),
                    "instruction": (d.get("instruction") or "")[:600], "response": (d.get("response") or "")[:1200],
                    "caption": d.get("caption")})
    return out


async def get_image(ds_id: str, image_id: str) -> dict | None:
    return await db.rag_dataset_images.find_one({"_id": image_id, "dataset": ds_id})


# --------------------------------------------------------------------------- learning at answer time
async def examples_for(question: str, namespaces: list[str] | None, count: int = 3, timeout: float = 1.5) -> list[dict]:
    """Solved tasks from imported code datasets that resemble this question, best first. [] when none is clearly relevant.
    Each: {instruction, response, lang, source, external_ok}. Never raises (a dataset problem must not break answering)."""
    try:
        sets = [d for d in await _active(("code", "text")) if namespaces is None or d.get("namespace") in namespaces]
        if not sets or not fmt.content_words(question):
            return []
        lang = fmt.question_lang(question)
        q: dict = {"$text": {"$search": keyword_query(question)}, "dataset": {"$in": [d["_id"] for d in sets]}}
        if lang:
            q["lang"] = {"$in": [lang, None]}
        cur = (db.rag_dataset_items.find(q, {"score": {"$meta": "textScore"}, "instruction": 1, "response": 1, "lang": 1, "dataset": 1})
               .sort([("score", {"$meta": "textScore"})]).limit(30))
        docs = await asyncio.wait_for(cur.to_list(30), timeout)
        meta = {d["_id"]: d for d in sets}
        cands = [{"instruction": d.get("instruction", ""), "response": d.get("response", ""), "lang": d.get("lang"),
                  "score": d.get("score"), "source": meta[d["dataset"]].get("title"),
                  "external_ok": bool(meta[d["dataset"]].get("external_ok"))} for d in docs if d.get("dataset") in meta]
        return fmt.rank_examples(question, cands, count, lang)
    except Exception as e:
        log.debug("examples_for skipped: %s", e)
        return []


async def captions_for(question: str, namespaces: list[str] | None, count: int = 3, timeout: float = 1.5) -> list[dict]:
    """Captions of imported image datasets close to an image request: [{caption, external_ok}]. Used as wording hints only."""
    try:
        sets = [d for d in await _active(("image",)) if namespaces is None or d.get("namespace") in namespaces]
        words = fmt.content_words(question)
        if not sets or not words:
            return []
        q = {"$text": {"$search": keyword_query(question)}, "dataset": {"$in": [d["_id"] for d in sets]}}
        cur = (db.rag_dataset_items.find(q, {"score": {"$meta": "textScore"}, "caption": 1, "dataset": 1})
               .sort([("score", {"$meta": "textScore"})]).limit(12))
        docs = await asyncio.wait_for(cur.to_list(12), timeout)
        meta = {d["_id"]: d for d in sets}
        out, seen = [], set()
        for d in docs:
            cap = (d.get("caption") or "").strip()
            if len(cap) < 8 or cap.lower() in seen or not set(fmt.content_words(cap)) & set(words):
                continue
            seen.add(cap.lower())
            out.append({"caption": cap[:300], "external_ok": bool(meta[d["dataset"]].get("external_ok"))})
            if len(out) >= count:
                break
        return out
    except Exception as e:
        log.debug("captions_for skipped: %s", e)
        return []


# --------------------------------------------------------------------------- learning by training: export
def _card(ds: dict, count: int) -> dict:
    note = ""
    if "magicoder" in (ds.get("ref") or "").lower():
        note = ("Magicoder datasets contain text written by OpenAI models: review OpenAI's terms of use before training "
                "or redistributing a model made from them.")
    return {"source": ds.get("source"), "ref": ds.get("ref"), "config": ds.get("config"), "split": ds.get("split"),
            "license": ds.get("license") or "unknown: check the dataset page", "records": count, "note": note,
            "exported_at": utcnow().isoformat()}


async def iter_export(ds_id: str, fmt_name: str) -> AsyncIterator[str]:
    """JSONL lines for a code/text dataset (fmt_name: magicoder | chat | alpaca)."""
    if fmt_name not in fmt.EXPORT_FORMATS:
        raise ValueError("format must be one of: " + ", ".join(sorted(fmt.EXPORT_FORMATS)))
    last = -1
    while True:
        batch = await db.rag_dataset_items.find({"dataset": ds_id, "n": {"$gt": last}}).sort("n", 1).limit(500).to_list(500)
        if not batch:
            return
        for d in batch:
            last = d["n"]
            if d.get("instruction") and d.get("response"):
                yield fmt.export_line(d, fmt_name) + "\n"


async def build_image_zip(ds_id: str, ds: dict, dest) -> int:
    """Write a zip with images/ + metadata.jsonl ({"file_name", "text"}: the layout `datasets` "imagefolder" and the diffusers
    text-to-image training script read) + dataset_card.json into the open binary file `dest`. Returns the number of pictures."""
    count = 0
    last = -1
    meta_lines: list[str] = []
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_STORED) as zf:
        while True:
            batch = await db.rag_dataset_items.find({"dataset": ds_id, "kind": "image", "n": {"$gt": last}}).sort("n", 1).limit(100).to_list(100)
            if not batch:
                break
            last = batch[-1]["n"]
            ids = [d["image_id"] for d in batch if d.get("image_id")]
            imgs = {i["_id"]: i async for i in db.rag_dataset_images.find({"_id": {"$in": ids}})}
            for d in batch:
                im = imgs.get(d.get("image_id"))
                if not im:
                    continue
                ext = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/gif": "gif"}.get(im["mime"], "bin")
                name = f"images/{d['n']:06d}.{ext}"
                zf.writestr(name, im["data"])
                meta_lines.append(json.dumps({"file_name": name, "text": d.get("caption") or ""}, ensure_ascii=False))
                count += 1
        zf.writestr("metadata.jsonl", "\n".join(meta_lines) + ("\n" if meta_lines else ""))
        zf.writestr("dataset_card.json", json.dumps(_card(ds, count), indent=2))
    return count


def code_card(ds: dict, count: int) -> dict:
    return _card(ds, count)
