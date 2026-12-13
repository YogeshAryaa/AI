import unittest
from unittest.mock import AsyncMock, patch

import httpx

from app import voicestudio as vs


_ORIG_ASYNC_CLIENT = httpx.AsyncClient


def _mock_client(handler):
    return _ORIG_ASYNC_CLIENT(transport=httpx.MockTransport(handler))


class VoiceStudioHelpersTests(unittest.TestCase):
    def test_clean_url(self):
        self.assertEqual(vs.clean_url("http://localhost:3900/"), "http://localhost:3900")
        self.assertEqual(vs.clean_url("https://voice.example.com/api/"), "https://voice.example.com/api")
        for bad in ("", "localhost:3900", "ftp://localhost:3900", "http://"):
            with self.assertRaises(ValueError):
                vs.clean_url(bad)

    def test_plain_speech_text(self):
        md = "## Leave Policy\n\n- **Annual leave**: 18 days. See [HR](https://example.com).\n```python\nprint(1)\n```"
        out = vs.plain_speech_text(md)
        self.assertEqual(out, "Leave Policy Annual leave: 18 days. See HR. Code snippet omitted.")
        long_text = ("This is a complete sentence. " * 200).strip()
        bounded = vs.plain_speech_text(long_text, limit=200)
        self.assertLessEqual(len(bounded), 200)
        self.assertTrue(bounded.endswith("."))

    def test_normalize_voices(self):
        payload = {
            "voices": [
                {"voice_id": "prof_1", "name": "Priya", "kind": "clone", "engine": "omnivoice"},
                {"id": "alloy", "name": "alloy"},
                {"voice_id": "prof_1", "name": "Duplicate"},
            ]
        }
        res = vs.normalize_voices(payload)
        self.assertEqual([v["id"] for v in res], ["prof_1", "alloy"])
        self.assertEqual(res[0]["engine"], "omnivoice")


class VoiceStudioClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_health_voices_speech_transcribe_and_profile(self):
        seen = []

        def handler(req: httpx.Request):
            seen.append((req.method, req.url.path, req.headers.get("authorization")))
            if req.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            if req.url.path == "/system/info":
                return httpx.Response(200, json={"ffmpeg_ok": True})
            if req.url.path == "/v1/audio/voices":
                return httpx.Response(200, json={"voices": [{"id": "v1", "name": "Studio Voice"}]})
            if req.url.path == "/profiles" and req.method == "GET":
                return httpx.Response(200, json=[{"id": "p1", "name": "Cloned Voice", "kind": "clone"}])
            if req.url.path == "/profiles" and req.method == "POST":
                return httpx.Response(200, json={"id": "p2", "name": "Narrator", "kind": "design"})
            if req.url.path == "/v1/audio/speech":
                return httpx.Response(200, content=b"RIFFWAVEBYTES", headers={"content-type": "audio/wav"})
            if req.url.path == "/v1/audio/transcriptions":
                return httpx.Response(200, json={"text": "Hello from VoiceStudio"})
            return httpx.Response(404, json={"detail": "Not found"})

        fake_cfg = {
            "url": "http://localhost:3900",
            "api_key": "secret-key",
            "has_api_key": True,
            "masked_key": "sec...key",
            "default_model": "tts-1",
            "default_voice": "alloy",
            "response_format": "wav",
        }
        with patch.object(vs, "get_config", AsyncMock(return_value=fake_cfg)), \
             patch("app.voicestudio.httpx.AsyncClient", side_effect=lambda **kw: _mock_client(handler)):
            h = await vs.health()
            self.assertTrue(h["ok"])
            self.assertTrue(h["system"]["ffmpeg_ok"])

            voices = await vs.list_voices()
            self.assertEqual([v["id"] for v in voices], ["v1", "p1"])

            audio, mime, ext, meta = await vs.synthesize("Hello world", voice="v1")
            self.assertEqual((audio, mime, ext, meta["voice"]), (b"RIFFWAVEBYTES", "audio/wav", "wav", "v1"))

            tr = await vs.transcribe("clip.wav", b"WAVDATA", language="en")
            self.assertEqual(tr["text"], "Hello from VoiceStudio")

            prof = await vs.create_profile(name="Narrator", kind="design", description="Warm baritone")
            self.assertEqual(prof["id"], "p2")

        self.assertTrue(all(auth == "Bearer secret-key" for _, _, auth in seen))

    async def test_speech_rejects_json_or_auth_errors(self):
        def handler(req: httpx.Request):
            if req.url.path == "/v1/audio/speech":
                return httpx.Response(401, json={"detail": "Invalid API key"})
            return httpx.Response(200, json={"detail": "unexpected json"}, headers={"content-type": "application/json"})

        fake_cfg = {
            "url": "http://localhost:3900",
            "api_key": "",
            "has_api_key": False,
            "masked_key": "",
            "default_model": "tts-1",
            "default_voice": "alloy",
            "response_format": "wav",
        }
        with patch.object(vs, "get_config", AsyncMock(return_value=fake_cfg)), \
             patch("app.voicestudio.httpx.AsyncClient", side_effect=lambda **kw: _mock_client(handler)):
            with self.assertRaises(vs.VoiceStudioError) as ctx:
                await vs.synthesize("Hello")
            self.assertEqual(ctx.exception.status, 401)


if __name__ == "__main__":
    unittest.main()
