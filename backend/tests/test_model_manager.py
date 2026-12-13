import json
import os
import unittest

os.environ.setdefault("ADMIN_TOKEN", "x" * 32)
os.environ.setdefault("APP_SECRET_KEY", "y" * 32)

import httpx

from app import model_manager as mm

P = {"_id": "1", "base_url": "http://localhost:11434/v1", "model": "qwen2.5-coder:3b, llama3.2:3b", "api_key": ""}


class NameTests(unittest.TestCase):
    def test_valid_and_invalid(self):
        for ok in ("magicoder:7b", "qwen2.5-coder:3b", "llama3.2", "x/z-image-turbo", "hf.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M", "user/model:latest"):
            self.assertTrue(mm.valid_model_name(ok), ok)
        for bad in ("", "a b", "../x", "http://evil.com/m", "evil.com/user/model", "registry.example.com/m:1", "m;rm -rf", "a" * 300, "-x", "a//b", "a:b:c"):
            self.assertFalse(mm.valid_model_name(bad), bad)

    def test_hf_name(self):
        self.assertEqual(mm.hf_pull_name("o/r"), "hf.co/o/r")
        self.assertEqual(mm.hf_pull_name("o/r", "Q4_K_M"), "hf.co/o/r:Q4_K_M")

    def test_put_first(self):
        self.assertEqual(mm.put_first("a, b, c", "b"), "b, a, c")
        self.assertEqual(mm.put_first("", "z"), "z")
        self.assertEqual(mm.put_first("a", "a"), "a")

    def test_progress_event(self):
        self.assertEqual(mm.progress_event({"status": "pulling abc", "total": 200, "completed": 50}), {"status": "pulling abc", "total": 200, "completed": 50, "percent": 25.0})
        self.assertEqual(mm.progress_event({"status": "success"}), {"status": "success"})
        self.assertEqual(mm.progress_event({"error": "pull model manifest: file does not exist"})["status"], "error")

    def test_mark_installed(self):
        cat = [{"id": "magicoder:7b"}, {"id": "llama3.2:3b"}, {"id": "x/z-image-turbo"}]
        marked = mm.mark_installed(cat, [{"name": "magicoder:7b"}])
        self.assertEqual([c["installed"] for c in marked], [True, False, False])


class OllamaCallTests(unittest.IsolatedAsyncioTestCase):
    async def test_pull_streams_progress_to_the_configured_server(self):
        seen = {}

        def handler(req: httpx.Request):
            seen.update(url=str(req.url), body=json.loads(req.content))
            lines = [{"status": "pulling manifest"}, {"status": "pulling aaa", "total": 100, "completed": 40}, {"status": "success"}]
            return httpx.Response(200, content="\n".join(json.dumps(l) for l in lines).encode())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            events = [e async for e in mm.pull(P, "magicoder:7b", c)]
        self.assertEqual(seen["url"], "http://localhost:11434/api/pull")           # /v1 removed: Ollama's own API
        self.assertEqual(seen["body"], {"model": "magicoder:7b", "stream": True})
        self.assertEqual([e["status"] for e in events], ["pulling manifest", "pulling aaa", "success"])
        self.assertEqual(events[1]["percent"], 40.0)

    async def test_pull_refuses_other_registries_without_calling_out(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: self.fail("must not be called"))) as c:
            with self.assertRaises(mm.ModelError):
                [e async for e in mm.pull(P, "evil.example.com/x/y", c)]
            with self.assertRaises(mm.ModelError):
                await mm.delete(P, "../x", c)

    async def test_installed_running_and_errors(self):
        def handler(req):
            if req.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "b:1", "size": 5, "details": {"parameter_size": "7B", "quantization_level": "Q4_0"}}, {"name": "a:1"}]})
            if req.url.path == "/api/ps":
                return httpx.Response(404)
            return httpx.Response(500, json={"error": "boom"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            have = await mm.installed(P, c)
            self.assertEqual([m["name"] for m in have], ["a:1", "b:1"])
            self.assertEqual(have[1]["parameters"], "7B")
            self.assertEqual(await mm.running(P, c), [])                  # old Ollama without /api/ps
            with self.assertRaises(mm.ModelError) as e:
                await mm.delete(P, "a:1", c)
            self.assertIn("boom", str(e.exception))


if __name__ == "__main__":
    unittest.main()
