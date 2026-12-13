import io
import unittest

import httpx

from app import hub_clients as hub


def client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


class ValidationTests(unittest.TestCase):
    def test_names(self):
        for ok in ("ise-uiuc/Magicoder-OSS-Instruct-75K", "squad", "lambdalabs/pokemon-blip-captions"):
            self.assertTrue(hub.valid_hf_id(ok), ok)
        for bad in ("", "../etc/passwd", "a/b/c", "a b", "a/b?x=1", "http://evil.com/x", "-x/y", "a/" + "b" * 200):
            self.assertFalse(hub.valid_hf_id(bad), bad)
        self.assertTrue(hub.valid_kaggle_ref("owner/some-dataset"))
        self.assertFalse(hub.valid_kaggle_ref("Owner/Data"))          # Kaggle refs are lower case
        self.assertFalse(hub.valid_kaggle_ref("owner/../x"))
        self.assertFalse(hub.valid_name("train/../x"))

    def test_host_allow_list(self):
        self.assertTrue(hub.host_allowed("https://datasets-server.huggingface.co/a.png", hub.HF_HOSTS))
        self.assertTrue(hub.host_allowed("https://huggingface.co/x", hub.HF_HOSTS))
        for bad in ("http://huggingface.co/x", "https://evilhuggingface.co/x", "https://huggingface.co.evil.com/x",
                    "https://169.254.169.254/latest", "https://localhost/x", "ftp://huggingface.co/x", "https:///x"):
            self.assertFalse(hub.host_allowed(bad, hub.HF_HOSTS), bad)

    def test_auth_headers(self):
        self.assertEqual(hub.kaggle_headers(hub.Creds(kaggle_token="KGAT_x"))["Authorization"], "Bearer KGAT_x")
        self.assertTrue(hub.kaggle_headers(hub.Creds(kaggle_username="u", kaggle_key="k"))["Authorization"].startswith("Basic "))
        self.assertNotIn("Authorization", hub.kaggle_headers(hub.Creds()))
        self.assertFalse(hub.Creds(kaggle_username="u").kaggle_ok)


class FetchTests(unittest.IsolatedAsyncioTestCase):
    async def test_token_goes_to_first_host_only_and_redirect_is_followed(self):
        seen = []

        def handler(req: httpx.Request):
            seen.append((req.url.host, req.headers.get("authorization")))
            if req.url.host == "www.kaggle.com":
                return httpx.Response(302, headers={"location": "https://storage.googleapis.com/bucket/file.zip?sig=1"})
            return httpx.Response(200, content=b"ZIPDATA")

        sink = io.BytesIO()
        async with client(handler) as c:
            n = await hub.kaggle_download("owner/data", hub.Creds(kaggle_token="KGAT_secret"), sink, 1000, c)
        self.assertEqual((n, sink.getvalue()), (7, b"ZIPDATA"))
        self.assertEqual(seen[0], ("www.kaggle.com", "Bearer KGAT_secret"))
        self.assertEqual(seen[1], ("storage.googleapis.com", None))          # the token never reaches the storage host

    async def test_redirect_to_other_host_is_refused(self):
        def handler(req):
            return httpx.Response(302, headers={"location": "https://evil.example.com/steal"})

        async with client(handler) as c:
            with self.assertRaises(hub.HubError) as e:
                await hub.fetch_limited("https://huggingface.co/x", allowed=hub.HF_HOSTS, max_bytes=100, client=c)
        self.assertIn("not an allowed host", str(e.exception))

    async def test_redirect_to_plain_http_and_loops_are_refused(self):
        async with client(lambda r: httpx.Response(302, headers={"location": "http://huggingface.co/x"})) as c:
            with self.assertRaises(hub.HubError):
                await hub.fetch_limited("https://huggingface.co/x", allowed=hub.HF_HOSTS, max_bytes=100, client=c)
        async with client(lambda r: httpx.Response(302, headers={"location": "https://huggingface.co/loop"})) as c:
            with self.assertRaises(hub.HubError) as e:
                await hub.fetch_limited("https://huggingface.co/x", allowed=hub.HF_HOSTS, max_bytes=100, client=c)
        self.assertIn("redirects", str(e.exception))

    async def test_size_limit_declared_and_streamed(self):
        async with client(lambda r: httpx.Response(200, content=b"x" * 500, headers={"content-length": "500"})) as c:
            with self.assertRaises(hub.HubError):
                await hub.fetch_limited("https://huggingface.co/x", allowed=hub.HF_HOSTS, max_bytes=100, client=c)
        async with client(lambda r: httpx.Response(200, content=b"x" * 500)) as c:       # no content-length header
            with self.assertRaises(hub.HubError):
                await hub.fetch_limited("https://huggingface.co/x", allowed=hub.HF_HOSTS, max_bytes=100, client=c)
            self.assertEqual(len(await hub.fetch_limited("https://huggingface.co/x", allowed=hub.HF_HOSTS, max_bytes=1000, client=c)), 500)

    async def test_error_messages_are_helpful_and_have_no_token(self):
        async with client(lambda r: httpx.Response(403)) as c:
            with self.assertRaises(hub.HubError) as e:
                await hub.kaggle_view("owner/data", hub.Creds(kaggle_token="KGAT_secret"), c)
        self.assertIn("access denied", str(e.exception))
        self.assertNotIn("KGAT_secret", str(e.exception))
        async with client(lambda r: httpx.Response(429, headers={"retry-after": "30"})) as c:
            with self.assertRaises(hub.HubError) as e:
                await hub.hf_rows("a/b", "default", "train", 0, 10, hub.Creds(), c)
        self.assertIn("30s", str(e.exception))

    async def test_kaggle_without_credentials_does_not_call_out(self):
        called = []
        async with client(lambda r: called.append(1) or httpx.Response(200, json=[])) as c:
            with self.assertRaises(hub.HubError):
                await hub.kaggle_search("x", hub.Creds(), 1, c)
        self.assertEqual(called, [])


class HuggingFaceTests(unittest.IsolatedAsyncioTestCase):
    async def test_rows_request_and_parsing(self):
        captured = {}

        def handler(req):
            captured["url"], captured["auth"] = req.url, req.headers.get("authorization")
            return httpx.Response(200, json={"features": [{"feature_idx": 0, "name": "problem", "type": {"dtype": "string", "_type": "Value"}},
                                                          {"feature_idx": 1, "name": "image", "type": {"_type": "Image"}}],
                                             "rows": [{"row_idx": 0, "row": {"problem": "x"}, "truncated_cells": []}], "num_rows_total": 75197})

        async with client(handler) as c:
            page = await hub.hf_rows("ise-uiuc/Magicoder-OSS-Instruct-75K", "default", "train", 200, 500, hub.Creds(hf_token="hf_x"), c)
        q = dict(captured["url"].params)
        self.assertEqual((q["offset"], q["length"], q["split"]), ("200", "100", "train"))        # length capped at the viewer's maximum
        self.assertEqual(captured["auth"], "Bearer hf_x")
        self.assertEqual(page["num_rows_total"], 75197)
        self.assertEqual(hub.feature_types(page["features"]), {"problem": "string", "image": "Image"})

    async def test_invalid_names_never_reach_the_network(self):
        async with client(lambda r: self.fail("must not be called")) as c:
            with self.assertRaises(hub.HubError):
                await hub.hf_rows("../x", "default", "train", 0, 1, hub.Creds(), c)
            with self.assertRaises(hub.HubError):
                await hub.hf_splits("a b", hub.Creds(), c)

    async def test_splits_and_search(self):
        def handler(req):
            if req.url.path == "/splits":
                return httpx.Response(200, json={"splits": [{"dataset": "a/b", "config": "default", "split": "train"}]})
            return httpx.Response(200, json=[{"id": "a/b", "downloads": 5, "likes": 1, "tags": ["license:mit", "task:x"], "gated": False}, {"nope": 1}])

        async with client(handler) as c:
            self.assertEqual(await hub.hf_splits("a/b", hub.Creds(), c), [{"config": "default", "split": "train"}])
            res = await hub.hf_search("datasets", "magic", hub.Creds(), client=c)
        self.assertEqual((res[0]["id"], res[0]["license"], len(res)), ("a/b", "mit", 1))

    async def test_no_readable_table(self):
        async with client(lambda r: httpx.Response(200, json={"splits": []})) as c:
            with self.assertRaises(hub.HubError):
                await hub.hf_splits("a/b", hub.Creds(), c)


if __name__ == "__main__":
    unittest.main()
