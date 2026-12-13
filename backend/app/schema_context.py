"""Database-aware code writing: tell a *local/trusted* AI the real field names of your collections.

When someone asks for code that touches their data ("write an API that lists candidates by skill"), a model that does not know
your collections invents field names and the code fails on first run. This module samples a few records from the MongoDB
collections connected under "Sync" and describes them as names and types only:

    - candidates (namespace hr, ~1,240 records): _id: ObjectId; name: string; skills: array<string>; experience_years: int|double

Privacy rules (enforced here and in intelligence.fallback_messages):
  * field NAMES and TYPES only, never values, and never fields whose name looks like a secret (password, token, hash...);
  * only collections in the namespaces the caller may read;
  * it is added to the prompt only for providers marked trusted/local, so it never goes to an online service.

The pure functions (infer_schema, render_collection, pick_relevant) need no database and are unit tested.
"""
from __future__ import annotations

import asyncio
import re
import time
from collections import Counter
from typing import Any

SAMPLE = 40               # records read per collection
MAX_FIELDS = 30           # fields listed per collection
MAX_COLLECTIONS = 4       # collections described per question
MAX_CHARS = 1800          # size of the whole block (it is added to a local model's prompt, so keep it small)
TTL_SECONDS = 600         # a collection is sampled again after this long
DEPTH = 2                 # how deep nested objects are listed

_DATA_WORDS = re.compile(
    r"\b(database|db|collection|collections|mongo|mongodb|query|queries|aggregat\w*|pipeline|schema|record|records|document|"
    r"documents|crud|report|filter|api|endpoint|model|models)\b", re.I)
_COMMON = {"name", "type", "date", "data", "text", "list", "code", "time", "title", "value", "status", "user", "from", "with"}
_TYPES = {"str": "string", "int": "int", "float": "double", "bool": "bool", "datetime": "date", "date": "date",
          "ObjectId": "ObjectId", "NoneType": "null", "bytes": "binary", "Decimal128": "decimal", "Int64": "long"}


def _tname(v: Any) -> str:
    if isinstance(v, list):
        inner = sorted({_tname(x) for x in v[:5]})
        return f"array<{'|'.join(inner)}>" if inner else "array"
    if isinstance(v, dict):
        return "object"
    return _TYPES.get(type(v).__name__, type(v).__name__)


def infer_schema(docs: list[dict], sensitive: re.Pattern | None = None, depth: int = DEPTH,
                 max_fields: int = MAX_FIELDS) -> list[dict]:
    """[{path, types, pct}] for the sampled records: dotted paths for nested objects, 'a[].b' for arrays of objects.
    pct = share of records that have the field. Secret-looking and embedding fields are left out."""
    counts: Counter = Counter()
    types: dict[str, set] = {}

    def walk(d: dict, prefix: str, level: int, seen: set) -> None:
        for k, v in d.items():
            k = str(k)
            if k == "embedding" or (sensitive and sensitive.search(k)):
                continue
            path = prefix + k
            types.setdefault(path, set()).add(_tname(v))
            if path not in seen:
                seen.add(path)
                counts[path] += 1
            if level < depth:
                if isinstance(v, dict):
                    walk(v, path + ".", level + 1, seen)
                elif isinstance(v, list) and v and isinstance(v[0], dict):
                    walk(v[0], path + "[].", level + 1, seen)

    for d in docs:
        if isinstance(d, dict):
            walk(d, "", 0, set())
    n = max(1, len([d for d in docs if isinstance(d, dict)]))
    fields = [{"path": p, "types": sorted(types[p]), "pct": counts[p] / n} for p in counts]
    fields.sort(key=lambda f: (f["path"] != "_id", -f["pct"], f["path"]))
    return fields[:max_fields]


def render_collection(name: str, namespace: str, count: int | None, fields: list[dict]) -> str:
    head = f"- {name} (namespace {namespace}" + (f", ~{count:,} records" if count else "") + ")"
    body = "; ".join(f"{f['path']}{'' if f['pct'] >= 0.9 else '?'}: {'|'.join(f['types'])}" for f in fields)
    return f"{head}: {body}" if body else head


def _norm(word: str) -> str:
    w = word.lower()
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def _words(text: str) -> set[str]:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    return {_norm(w) for w in re.findall(r"[A-Za-z0-9]+", spaced)}


def name_matches(question: str, collection: str) -> bool:
    """The question mentions the collection by name ("candidates", "job_applications", "jobApplications")."""
    q = _words(question)
    parts = _words(collection.split(".")[-1].replace("_", " ").replace("-", " "))
    return bool(parts) and parts <= q


def pick_relevant(question: str, schemas: list[dict], limit: int = MAX_COLLECTIONS) -> list[dict]:
    """schemas: [{name, namespace, count, fields}]. Collections named in the question, plus any whose field names appear in it
    (two or more distinct, reasonably specific fields). Best matches first."""
    q = _words(question)
    scored = []
    for s in schemas:
        named = name_matches(question, s["name"])
        leaf = set().union(*(_words(f["path"].split(".")[-1].replace("[]", "")) for f in s["fields"])) if s["fields"] else set()   # experience_years -> experience, year
        hits = {w for w in leaf & q if len(w) >= 4 and w not in _COMMON}
        if named or len(hits) >= 2:
            scored.append((named, len(hits), s))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    return [s for _, _, s in scored[:limit]]


def render(question: str, schemas: list[dict], all_names: list[str] | None = None) -> str:
    """The prompt block, or "" when nothing is relevant."""
    chosen = pick_relevant(question, schemas)
    if not chosen:
        if all_names and _DATA_WORDS.search(question):
            return ("YOUR DATABASE: the connected collections are " + ", ".join(sorted(all_names)[:40]) +
                    ". Ask which one to use if it is not clear; do not invent field names.")
        return ""
    lines = ["YOUR DATABASE SCHEMA (MongoDB; field names and types sampled from your own records, no values; "
             "'?' = not in every record). Use exactly these names:"]
    for s in chosen:
        lines.append(render_collection(s["name"], s["namespace"], s.get("count"), s["fields"]))
    text = "\n".join(lines)
    return text if len(text) <= MAX_CHARS else text[: MAX_CHARS].rsplit(";", 1)[0] + " …"


# ------------------------------------------------------------------ database side
_cache: dict[str, tuple[float, dict | None]] = {}


async def _sample(src: dict) -> dict | None:
    from . import knowledge, sync   # imported here so the pure functions above need no database

    key = f"{src['_id']}|{src.get('filter') and str(src.get('filter'))}"
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < TTL_SECONDS:
        return hit[1]
    result = None
    try:
        col = sync._col(src)
        docs = await asyncio.wait_for(col.find(src.get("filter") or {}).limit(SAMPLE).to_list(SAMPLE), 4)
        count = None
        try:
            count = await asyncio.wait_for(col.estimated_document_count(), 2)
        except Exception:
            pass
        if docs:
            result = {"name": src.get("collection") or str(src["_id"]), "namespace": src.get("namespace") or knowledge.DEFAULT_NS,
                      "count": count, "fields": infer_schema(docs, knowledge.SENSITIVE_FIELD)}
    except Exception:
        result = None   # an unreachable or empty source must never break answering
    _cache[key] = (time.monotonic(), result)
    return result


async def for_question(question: str, namespaces: list[str] | None) -> str:
    """Schema text for a coding question, or "". `namespaces` = what the caller may read (None = everything)."""
    from .db import db

    try:
        sources = await db.sync_sources.find({}).to_list(200)
    except Exception:
        return ""
    sources = [s for s in sources if s.get("enabled", True) and (namespaces is None or (s.get("namespace") or "default") in namespaces)]
    if not sources:
        return ""
    names = [str(s.get("collection") or s["_id"]) for s in sources]
    named = [s for s, n in zip(sources, names) if name_matches(question, n)]
    if named:
        targets = named[:MAX_COLLECTIONS]
    elif _DATA_WORDS.search(question):
        targets = sources[:12]       # no collection named: look at all of them, keep those whose fields match
    else:
        return ""
    sampled = [x for x in await asyncio.gather(*(_sample(s) for s in targets)) if x]
    return render(question, sampled, names)
