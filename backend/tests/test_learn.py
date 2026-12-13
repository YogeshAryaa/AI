import os
import unittest

os.environ.setdefault("ADMIN_TOKEN", "x" * 32)
os.environ.setdefault("APP_SECRET_KEY", "y" * 32)

from app import learn

Q = "write a python function to parse a csv file into dictionaries"
GOOD = "Here:\n```python\nimport csv\n\ndef parse(path):\n    with open(path) as f:\n        return list(csv.DictReader(f))\n```"


class EligibilityTests(unittest.TestCase):
    def test_good_answer_is_kept(self):
        self.assertIsNone(learn.eligible(Q, GOOD))

    def test_not_kept(self):
        self.assertEqual(learn.eligible("hi", GOOD), "question length")
        self.assertEqual(learn.eligible(Q, "Use the csv module, it is simple and works well for this."), "no code block")
        self.assertIn("syntax", learn.eligible(Q, "```python\ndef f(x)\n    return x\n```\n" + "x" * 40))
        self.assertEqual(learn.eligible(Q, GOOD.rsplit("```", 1)[0]), "answer cut off")

    def test_secrets_and_personal_data_are_never_learned(self):
        for leak in ('password = "hunter2-real"', "key sk-abcdefghijklmnopqrstuvwx", "ghp_" + "a" * 30, "mongodb://admin:s3cr3t@db.internal:27017/x",
                     "write to ravi.kumar@acme-corp.in", "call 98765 43210 now", "hf_" + "b" * 30,
                     "-----BEGIN RSA PRIVATE KEY-----", "token: " + "f" * 40):
            self.assertIn("secret", learn.eligible(Q, GOOD.replace("    with open", f"    # {leak}\n    with open", 1)) or "", leak)
        self.assertIn("secret", learn.eligible("my email is ravi.kumar@acme-corp.in, " + Q, GOOD))

    def test_harmless_lookalikes_pass(self):
        ok = GOOD.replace("        return", "        # user@example.com, version 3.11.2024\n        return", 1)
        self.assertIsNone(learn.eligible(Q, ok))

    def test_namespace_choice(self):
        self.assertEqual(learn.pick_namespace(None), "default")
        self.assertEqual(learn.pick_namespace([]), "default")
        self.assertEqual(learn.pick_namespace(["HR"]), "hr")
        self.assertIsNone(learn.pick_namespace(["hr", "dev"]))     # may mix namespaces: not learned

    def test_language(self):
        self.assertEqual(learn.answer_lang(GOOD, Q), "python")
        self.assertEqual(learn.answer_lang("```\nx\n```", "write a rust function"), "rust")


if __name__ == "__main__":
    unittest.main()
