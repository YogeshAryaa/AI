import unittest

import numpy as np

from app.semcache import SemanticCache


def unit(*xs):
    v = np.asarray(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


def same(a, b):  # stand-in for knowledge._same_meaning
    return a.lower().split() == b.lower().split() or a.replace("please ", "") == b.replace("please ", "")


def doc(q, vec, ns="default", **kw):
    return {"question": q, "answer": f"A:{q}", "embedding": vec.tolist(), "ns_key": ns, "namespaces": [ns],
            "prompt_version": 2, **kw}


class SemanticCacheTests(unittest.TestCase):
    def setUp(self):
        self.c = SemanticCache(max_items=5)
        self.v1, self.v2 = unit(1, 0, 0), unit(0, 1, 0)
        self.c.replace_all([doc("notice period", self.v1), doc("leave policy", self.v2)])

    def look(self, q, v, ns="default", th=0.97):
        return self.c.lookup(v, ns, th, q, same, prompt_version=2)

    def test_hit_and_miss(self):
        self.assertEqual(self.look("notice period", self.v1)["answer"], "A:notice period")
        self.assertIsNone(self.look("notice period", unit(1, 1, 0)))           # below threshold

    def test_namespace_and_prompt_version_isolation(self):
        self.assertIsNone(self.look("notice period", self.v1, ns="other"))
        self.assertIsNone(self.c.lookup(self.v1, "default", 0.9, "notice period", same, prompt_version=3))

    def test_similar_vector_but_different_meaning_is_rejected(self):
        self.assertIsNone(self.look("phone of rahul", self.v1))

    def test_add_is_newest_first_and_bounded(self):
        for i in range(8):
            self.c.add({"question": f"q{i}", "answer": f"a{i}", "ns_key": "default", "namespaces": ["default"], "prompt_version": 2},
                       unit(0, 0, 1) + 0.001 * i)
        self.assertEqual(len(self.c), 5)
        self.assertEqual(self.c.entries[0]["question"], "q7")
        self.assertEqual(self.look("q7", unit(0, 0, 1) + 0.007, th=0.9)["answer"], "a7")

    def test_clear_by_namespace(self):
        self.c.add({"question": "x", "answer": "x", "ns_key": "hr", "namespaces": ["hr"], "prompt_version": 2}, unit(0, 0, 1))
        self.c.add({"question": "all", "answer": "all", "ns_key": "*", "namespaces": ["*"], "prompt_version": 2}, unit(1, 1, 1))
        self.assertEqual(self.c.clear(["hr"]), 2)                               # hr + the "*" entry
        self.assertEqual(sorted(e["question"] for e in self.c.entries), ["leave policy", "notice period"])
        self.assertEqual(self.look("leave policy", self.v2)["answer"], "A:leave policy")   # rows still aligned
        self.assertEqual(self.c.clear(None), 2)
        self.assertEqual(len(self.c), 0)

    def test_dimension_changes_are_safe(self):
        self.assertIsNone(self.c.lookup(unit(1, 0, 0, 0), "default", 0.5, "notice period", same))
        self.c.replace_all([doc("a", unit(1, 0)), doc("b", unit(1, 0, 0))])   # mixed sizes: keep the first size only
        self.assertEqual(len(self.c), 1)
        self.c.replace_all([])
        self.assertIsNone(self.look("a", unit(1, 0)))


if __name__ == "__main__":
    unittest.main()
