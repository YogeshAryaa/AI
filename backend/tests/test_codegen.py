import unittest

from app import codegen


class CodegenTests(unittest.TestCase):
    def test_valid_python_passes(self):
        self.assertEqual(codegen.find_problems("```python\ndef f(x):\n    return x + 1\n```"), [])

    def test_broken_python_is_found_with_line(self):
        (p,) = codegen.find_problems("Here:\n```python\ndef f(x)\n    return x\n```")
        self.assertEqual(p.lang, "python")
        self.assertEqual(p.line, 1)

    def test_snippets_that_are_not_checkable_are_left_alone(self):
        self.assertEqual(codegen.find_problems("```python\n>>> 1 +\n```"), [])                 # REPL session
        self.assertEqual(codegen.find_problems("```python\nprint(\n```"), [])                   # one line: probably an excerpt
        self.assertEqual(codegen.find_problems("```javascript\nfunction (\n```"), [])           # no safe parser: never guessed
        self.assertEqual(codegen.find_problems("```python\n    x = 1\n    y = 2\n```"), [])    # indented excerpt

    def test_json(self):
        self.assertEqual(codegen.find_problems('```json\n{"a": 1}\n```'), [])
        self.assertEqual(len(codegen.find_problems('```json\n{"a": 1,}\n```')), 1)

    def test_truncation_detection(self):
        self.assertTrue(codegen.has_unclosed_fence("text\n```python\ndef f():\n    pass"))
        self.assertFalse(codegen.has_unclosed_fence("```python\npass\n```"))

    def test_repair_flow_text(self):
        (p,) = codegen.find_problems("```python\ndef f(x)\n    return x\n```")
        msgs = codegen.repair_messages("write f", p)
        self.assertIn("syntax error", msgs[0]["content"])
        fixed = codegen.first_block("```python\ndef f(x):\n    return x\n```", "python")
        self.assertIn("Corrected version", codegen.correction_note(p, fixed))
        self.assertIn("Check before using", codegen.correction_note(p, None))


if __name__ == "__main__":
    unittest.main()
