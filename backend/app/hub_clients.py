"""Talking to Hugging Face and Kaggle. Only fixed, well-known hosts are ever contacted; the admin picks a dataset *name*, never a URL.

Safety rules kept here:
  * dataset / model / Kaggle names are validated with a strict pattern before they go into a URL;
  * downloads follow redirects by hand and only to an allow-list of hosts over https; the access token is sent to the first
    host (huggingface.co / kaggle.com) only, never to the storage host it redirects to;
  * every download has a hard size limit and streams to a sink instead of holding a huge body in memory;
  * error messages never contain a token.
"""
from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

HF_HUB = "https://huggingface.co"
HF_VIEWER = "https://datasets-server.huggingface.co"
KAGGLE_API = "https://www.kaggle.com/api/v1"
USER_AGENT = "ask-my-data-hub/2.6"

HF_HOSTS = ("huggingface.co", "hf.co")
KAGGLE_HOSTS = ("kaggle.com", "googleapis.com", "kaggleusercontent.com")
PAGE = 100                       # rows per request: the dataset viewer's maximum

_HF_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$")
_KAGGLE_REF = re.compile(r"^[a-z0-9][a-z0-9._-]{0,60}/[a-z0-9][a-z0-9._-]{0,100}$")
_NAME = re.compile(r"^[A-Za-z0-9._-]{1,100}$")


class HubError(Exception):
    """A problem the admin can act on. The text is safe to show (it never holds a token)."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Creds:
    hf_token: str = ""
    kaggle_username: str = ""
    kaggle_key: str = ""
    kaggle_token: str = ""

    @property
    def kaggle_ok(self) -> bool:
        return bool(self.kaggle_token or (self.kaggle_username and self.kaggle_key))


def valid_hf_id(ref: str) -> bool:
    return bool(_HF_ID.match(ref or ""))


def valid_kaggle_ref(ref: str) -> bool:
    return bool(_KAGGLE_REF.match(ref or ""))


def valid_name(value: str) -> bool:
    """Config / split names."""
    return bool(_NAME.match(value or ""))


def host_allowed(url: str, suffixes: tuple[str, ...]) -> bool:
    try:
        u = urlparse(url)
    except ValueError:
        return False
    host = (u.hostname or "").lower()
    return u.scheme == "https" and bool(host) and any(host == s or host.endswith("." + s) for s in suffixes)


def _hf_headers(c: Creds) -> dict[str, str]:
    h = {"User-Agent": USER_AGENT}
    if c.hf_token:
        h["Authorization"] = f"Bearer {c.hf_token}"
    return h


def kaggle_headers(c: Creds) -> dict[str, str]:
    h = {"User-Agent": USER_AGENT}
    if c.kaggle_token:
        h["Authorization"] = f"Bearer {c.kaggle_token}"
    elif c.kaggle_username and c.kaggle_key:
        h["Authorization"] = "Basic " + base64.b64encode(f"{c.kaggle_username}:{c.kaggle_key}".encode()).decode()
    return h


def _explain(r: httpx.Response, what: str, needs: str) -> HubError:
    code = r.status_code
    if code in (401, 403):
        return HubError(f"{what}: access denied ({code}). {needs}", code)
    if code == 404:
        return HubError(f"{what}: not found (404). Check the name; private or gated items also answer 404 without a token.", code)
    if code == 429:
        wait = r.headers.get("retry-after", "")
        return HubError(f"{what}: rate limit reached" + (f", retry after {wait}s" if wait.isdigit() else "") + ".", code)
    return HubError(f"{what}: HTTP {code}", code)


def _client(client: httpx.AsyncClient | None) -> tuple[httpx.AsyncClient, bool]:
    if client is not None:
        return client, False
    return httpx.AsyncClient(timeout=httpx.Timeout(60, connect=15), follow_redirects=False), True


async def _get_json(url: str, params: dict | None, headers: dict, what: str, needs: str,
                    client: httpx.AsyncClient | None = None) -> Any:
    c, own = _client(client)
    try:
        r = await c.get(url, params=params, headers=headers)
    except httpx.HTTPError as e:
        raise HubError(f"{what}: could not connect ({type(e).__name__}). Is this server allowed to reach the internet?") from None
    finally:
        if own:
            await c.aclose()
    if r.status_code != 200:
        raise _explain(r, what, needs)
    try:
        return r.json()
    except ValueError:
        raise HubError(f"{what}: the answer was not JSON") from None


# --------------------------------------------------------------------------- Hugging Face
def _license(tags: list) -> str:
    return next((t.split(":", 1)[1] for t in tags if isinstance(t, str) and t.startswith("license:")), "")


async def hf_search(kind: str, query: str, creds: Creds, limit: int = 20, gguf: bool = False,
                    client: httpx.AsyncClient | None = None) -> list[dict]:
    """Hub search. kind = 'datasets' | 'models'. Sorted by downloads."""
    if kind not in ("datasets", "models"):
        raise HubError("kind must be datasets or models")
    params: dict[str, Any] = {"search": query[:100], "limit": max(1, min(limit, 50)), "sort": "downloads", "direction": -1}
    if kind == "models" and gguf:
        params["filter"] = "gguf"
    data = await _get_json(f"{HF_HUB}/api/{kind}", params, _hf_headers(creds), "Hugging Face search",
                           "Add a Hugging Face token under Credentials.", client)
    out = []
    for d in data if isinstance(data, list) else []:
        rid = d.get("id") or d.get("modelId")
        if not isinstance(rid, str):
            continue
        tags = d.get("tags") or []
        out.append({"id": rid, "downloads": d.get("downloads"), "likes": d.get("likes"), "license": _license(tags),
                    "gated": bool(d.get("gated")), "private": bool(d.get("private")),
                    "updated": d.get("lastModified"), "tags": [t for t in tags if isinstance(t, str)][:8]})
    return out


async def hf_splits(dataset: str, creds: Creds, client: httpx.AsyncClient | None = None) -> list[dict]:
    """[{config, split}] of a dataset the viewer can read (it needs the dataset's parquet export)."""
    if not valid_hf_id(dataset):
        raise HubError("not a valid Hugging Face dataset name (use owner/name)")
    data = await _get_json(f"{HF_VIEWER}/splits", {"dataset": dataset}, _hf_headers(creds), "Hugging Face dataset",
                           "This dataset is gated or private: add a Hugging Face token (and accept its terms on the website).", client)
    splits = [{"config": s.get("config"), "split": s.get("split")} for s in (data.get("splits") or []) if isinstance(s, dict)]
    if not splits:
        raise HubError("Hugging Face has no readable table for this dataset (it may be images-only without a parquet export, "
                       "still being processed, or not a dataset).")
    return splits


async def hf_rows(dataset: str, config: str, split: str, offset: int, length: int, creds: Creds,
                  client: httpx.AsyncClient | None = None) -> dict:
    """One page (<= 100 rows) of a split: {features, rows: [{row_idx, row}], num_rows_total}."""
    if not (valid_hf_id(dataset) and valid_name(config) and valid_name(split)):
        raise HubError("invalid dataset, config or split name")
    params = {"dataset": dataset, "config": config, "split": split, "offset": max(0, offset), "length": max(1, min(length, PAGE))}
    data = await _get_json(f"{HF_VIEWER}/rows", params, _hf_headers(creds), "Hugging Face rows",
                           "Gated or private dataset: add a Hugging Face token.", client)
    return {"features": data.get("features") or [], "rows": data.get("rows") or [], "num_rows_total": data.get("num_rows_total")}


def feature_types(features: list[dict]) -> dict[str, str]:
    """{column: 'Image' | 'string' | 'int64' ...} from the viewer's feature list."""
    out = {}
    for f in features:
        t = f.get("type") or {}
        out[f.get("name", "")] = t.get("_type") if t.get("_type") in ("Image", "Audio") else str(t.get("dtype") or t.get("_type") or "")
    return out


# --------------------------------------------------------------------------- Kaggle
async def kaggle_search(query: str, creds: Creds, page: int = 1, client: httpx.AsyncClient | None = None) -> list[dict]:
    if not creds.kaggle_ok:
        raise HubError("Kaggle needs your username and API key (or a KGAT_ token): add them under Credentials.", 401)
    data = await _get_json(f"{KAGGLE_API}/datasets/list", {"search": query[:100], "page": max(1, page)}, kaggle_headers(creds),
                           "Kaggle search", "Check the Kaggle username/key (Kaggle > Settings > API).", client)
    out = []
    for d in data if isinstance(data, list) else []:
        ref = d.get("ref") or ""
        if not isinstance(ref, str) or not valid_kaggle_ref(ref.lower()):
            continue
        out.append({"id": ref, "title": d.get("title"), "downloads": d.get("downloadCount"), "likes": d.get("voteCount"),
                    "size_bytes": d.get("totalBytes"), "size": d.get("size"), "license": d.get("licenseName") or "",
                    "updated": d.get("lastUpdated")})
    return out


async def kaggle_view(ref: str, creds: Creds, client: httpx.AsyncClient | None = None) -> dict:
    if not valid_kaggle_ref(ref):
        raise HubError("not a valid Kaggle dataset (use owner/dataset-name, lower case)")
    if not creds.kaggle_ok:
        raise HubError("Kaggle needs your username and API key (or a KGAT_ token): add them under Credentials.", 401)
    d = await _get_json(f"{KAGGLE_API}/datasets/view/{ref}", None, kaggle_headers(creds), "Kaggle dataset",
                        "Check the Kaggle credentials; some datasets need their rules accepted on kaggle.com first.", client)
    lic = d.get("licenses") or []
    return {"id": ref, "title": d.get("title"), "size_bytes": d.get("totalBytes"),
            "license": (lic[0].get("name") if lic and isinstance(lic[0], dict) else d.get("licenseName")) or ""}


# --------------------------------------------------------------------------- limited downloads
async def fetch_limited(url: str, *, allowed: tuple[str, ...], max_bytes: int, sink=None, headers: dict | None = None,
                        auth_hosts: tuple[str, ...] = (), max_redirects: int = 4, client: httpx.AsyncClient | None = None,
                        what: str = "download", needs: str = "") -> bytes | int:
    """GET with a size limit. Redirects are followed only to `allowed` hosts over https; `headers` (token) go to `auth_hosts` only.
    Returns the bytes, or the byte count when a `sink` (object with .write) is given."""
    c, own = _client(client)
    try:
        hops = 0
        while True:
            if not host_allowed(url, allowed):
                raise HubError(f"{what}: refused to contact {urlparse(url).hostname or 'that address'} (not an allowed host)")
            send = {"User-Agent": USER_AGENT}
            if headers and host_allowed(url, auth_hosts):
                send.update(headers)
            try:
                async with c.stream("GET", url, headers=send) as r:
                    if r.status_code in (301, 302, 303, 307, 308):
                        hops += 1
                        loc = r.headers.get("location")
                        if not loc or hops > max_redirects:
                            raise HubError(f"{what}: too many redirects")
                        url = urljoin(url, loc)
                        continue
                    if r.status_code != 200:
                        await r.aread()
                        raise _explain(r, what, needs)
                    declared = r.headers.get("content-length")
                    if declared and declared.isdigit() and int(declared) > max_bytes:
                        raise HubError(f"{what}: {int(declared) / 1e6:.0f} MB is larger than the limit of {max_bytes / 1e6:.0f} MB "
                                       "(raise DATASET_MAX_MB or pick a smaller dataset)")
                    total, chunks = 0, []
                    async for chunk in r.aiter_bytes(65536):
                        total += len(chunk)
                        if total > max_bytes:
                            raise HubError(f"{what}: larger than the limit of {max_bytes / 1e6:.0f} MB")
                        if sink is not None:
                            sink.write(chunk)
                        else:
                            chunks.append(chunk)
                    return total if sink is not None else b"".join(chunks)
            except httpx.HTTPError as e:
                raise HubError(f"{what}: connection problem ({type(e).__name__})") from None
    finally:
        if own:
            await c.aclose()


async def hf_image(url: str, max_bytes: int, client: httpx.AsyncClient | None = None) -> bytes:
    """A picture from a dataset-viewer row (signed URL on a Hugging Face host)."""
    return await fetch_limited(url, allowed=HF_HOSTS, max_bytes=max_bytes, client=client, what="image download")


async def kaggle_download(ref: str, creds: Creds, sink, max_bytes: int, client: httpx.AsyncClient | None = None) -> int:
    """Download a Kaggle dataset zip into `sink` (a file object). Returns bytes written."""
    if not valid_kaggle_ref(ref):
        raise HubError("not a valid Kaggle dataset (use owner/dataset-name, lower case)")
    if not creds.kaggle_ok:
        raise HubError("Kaggle needs your username and API key (or a KGAT_ token): add them under Credentials.", 401)
    return await fetch_limited(f"{KAGGLE_API}/datasets/download/{ref}", allowed=KAGGLE_HOSTS, max_bytes=max_bytes, sink=sink,
                               headers=kaggle_headers(creds), auth_hosts=("kaggle.com",), client=client, what="Kaggle download",
                               needs="Check the credentials; some datasets need their rules accepted on kaggle.com first.")
