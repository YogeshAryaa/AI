import json
import unittest

from app import ollama

P = {"base_url": "http://localhost:11434/v1", "model": "qwen2.5-coder:7b", "api_key": ""}
MSGS = [{"role": "system", "content": "x" * 300}, {"role": "user", "content": "hi"}]


class OllamaRequestTests(unittest.TestCase):
    def test_detection(self):
        self.assertTrue(ollama.is_ollama(P))
        self.assertTrue(ollama.is_ollama({"base_url": "http://ollama:8080/v1"}))
        self.assertFalse(ollama.is_ollama({"base_url": "https://api.openai.com/v1"}))
        self.assertFalse(ollama.is_ollama({"base_url": "http://localhost:11434/v1", "api_type": "openai"}))
        self.assertTrue(ollama.is_ollama({"base_url": "https://gpu.example.com/v1", "api_type": "ollama"}))

    def test_chat_request_sets_context_keep_alive_and_limits(self):
        url, headers, body = ollama.chat_request(P, MSGS, True, 0.15, 800, "24h", 8192)
        self.assertEqual(url, "http://localhost:11434/api/chat")
        self.assertEqual((body["options"]["num_ctx"], body["options"]["num_predict"], body["options"]["temperature"]), (8192, 800, 0.15))
        self.assertEqual(body["keep_alive"], "24h")
        self.assertTrue(body["stream"])

    def test_context_is_stable_power_of_two_and_grows_for_long_prompts(self):
        self.assertEqual(ollama.pick_num_ctx(MSGS, 500), 8192)
        long = [{"role": "user", "content": "word " * 9000}]
        ctx = ollama.pick_num_ctx(long, 1000)
        self.assertEqual(ctx, 16384)
        self.assertEqual(ollama.pick_num_ctx(long, 1000), ctx)                        # same input, same value: no model reload
        self.assertEqual(ollama.pick_num_ctx([{"role": "user", "content": "x" * 400000}], 1000), ollama.MAX_NUM_CTX)

    def test_keep_alive_numbers(self):
        self.assertEqual(ollama.chat_request(P, MSGS, False, 0.2, 10, "-1")[2]["keep_alive"], -1)

    def test_stream_lines(self):
        ev = ollama.parse_line(json.dumps({"message": {"content": "He"}, "done": False}))
        self.assertEqual((ev["text"], ev["done"]), ("He", False))
        end = ollama.parse_line(json.dumps({"done": True, "eval_count": 100, "eval_duration": 2_000_000_000, "prompt_eval_count": 50}))
        self.assertEqual(end["stats"]["tokens_per_second"], 50.0)
        self.assertEqual(ollama.parse_line("not json")["text"], "")
        self.assertEqual(ollama.parse_line(json.dumps({"error": "model not found"}))["error"], "model not found")

    def test_choose_models_puts_coder_first_and_skips_embeddings(self):
        tags = {"models": [{"name": "nomic-embed-text:latest"}, {"name": "llama3.2:3b", "details": {"parameter_size": "3.2B"}},
                           {"name": "qwen2.5-coder:7b", "details": {"parameter_size": "7.6B"}}, {"name": "qwen2.5-coder:1.5b"}]}
        got = ollama.choose_models(tags)
        self.assertEqual(got["models"][0], "qwen2.5-coder:7b")
        self.assertIn("nomic-embed-text:latest", got["skipped"])
        self.assertNotIn("nomic-embed-text:latest", got["models"])


if __name__ == "__main__":
    unittest.main()
