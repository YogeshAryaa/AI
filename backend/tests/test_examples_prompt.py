import unittest

from app import intelligence as ai

SYSTEM = "You are a helpful assistant."
EX = {"instruction": "Write a function that parses a CSV file and returns rows as dictionaries", "lang": "python", "source": "Magicoder",
      "response": "```python\nimport csv\n\ndef parse(p):\n    return list(csv.DictReader(open(p)))\n```", "external_ok": False}
Q = "write a python function to parse a csv file"
LOCAL = {"name": "Ollama", "model": "qwen2.5-coder:7b", "base_url": "http://localhost:11434/v1", "trusted": True}
ONLINE = {"name": "Cloud", "model": "big-model", "base_url": "https://api.example.com/v1", "trusted": False}


def system_of(msgs):
    return msgs[0]["content"]


class ExamplePromptTests(unittest.TestCase):
    def test_trusted_provider_gets_example(self):
        text = system_of(ai.fallback_messages(SYSTEM, Q, "coding", LOCAL, examples=[EX]))
        self.assertIn("REFERENCE EXAMPLES", text)
        self.assertIn("csv.DictReader", text)

    def test_private_dataset_never_goes_to_online_provider(self):
        text = system_of(ai.fallback_messages(SYSTEM, Q, "coding", ONLINE, examples=[EX]))
        self.assertNotIn("REFERENCE EXAMPLES", text)
        self.assertNotIn("csv.DictReader", text)

    def test_dataset_cleared_for_online_use_is_sent(self):
        text = system_of(ai.fallback_messages(SYSTEM, Q, "coding", ONLINE, examples=[{**EX, "external_ok": True}]))
        self.assertIn("csv.DictReader", text)

    def test_only_for_coding_and_order_is_cache_friendly(self):
        self.assertNotIn("REFERENCE EXAMPLES", system_of(ai.fallback_messages(SYSTEM, Q, "general", LOCAL, examples=[EX])))
        text = system_of(ai.fallback_messages(SYSTEM, Q, "coding", LOCAL, extra_context="YOUR DATABASE SCHEMA: x", examples=[EX]))
        self.assertLess(text.index("REFERENCE EXAMPLES"), text.index("YOUR DATABASE SCHEMA"))
        self.assertLess(text.index(SYSTEM), text.index("REFERENCE EXAMPLES"))       # static instructions first

    def test_small_model_budget_drops_long_example(self):
        long_ex = {**EX, "response": "```python\n" + "x = 1\n" * 300 + "```"}
        tiny = {**LOCAL, "model": "qwen2.5-coder:1.5b"}
        self.assertNotIn("REFERENCE EXAMPLES", system_of(ai.fallback_messages(SYSTEM, Q, "coding", tiny, examples=[long_ex])))
        self.assertIn("REFERENCE EXAMPLES", system_of(ai.fallback_messages(SYSTEM, Q, "coding", {**LOCAL, "model": "qwen2.5-coder:32b"}, examples=[long_ex])))

    def test_no_examples_changes_nothing(self):
        self.assertEqual(ai.fallback_messages(SYSTEM, Q, "coding", LOCAL), ai.fallback_messages(SYSTEM, Q, "coding", LOCAL, examples=[]))

    def test_budgets_follow_model_size(self):
        self.assertLess(ai.example_budget({**LOCAL, "model": "llama3.2:3b"}), ai.example_budget(LOCAL))
        self.assertLess(ai.example_budget(LOCAL), ai.example_budget(ONLINE))


if __name__ == "__main__":
    unittest.main()
