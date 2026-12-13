import re
import unittest

from app import schema_context as sc

SENSITIVE = re.compile(r"password|token|secret|hash", re.I)
DOCS = [
    {"_id": 1, "name": "Asha", "skills": ["python", "sql"], "experience_years": 4, "password_hash": "zzz", "embedding": [0.1],
     "contact": {"email": "a@x.com", "phone": "1"}},
    {"_id": 2, "name": "Ravi", "skills": ["java"], "experience_years": 2.5},
]


class SchemaTests(unittest.TestCase):
    def test_names_and_types_only_no_values_no_secrets(self):
        fields = sc.infer_schema(DOCS, SENSITIVE)
        text = sc.render_collection("candidates", "hr", 1240, fields)
        self.assertIn("skills: array<string>", text)
        self.assertIn("experience_years: double|int", text)
        self.assertIn("contact.email", text)
        for hidden in ("password_hash", "embedding", "Asha", "a@x.com"):
            self.assertNotIn(hidden, text)

    def test_optional_fields_are_marked(self):
        text = sc.render_collection("c", "hr", None, sc.infer_schema(DOCS, SENSITIVE))
        self.assertIn("contact?: object", text)

    def test_collection_picked_by_name_or_fields(self):
        schemas = [{"name": "candidates", "namespace": "hr", "count": 1, "fields": sc.infer_schema(DOCS, SENSITIVE)},
                   {"name": "invoices", "namespace": "fin", "count": 1, "fields": [{"path": "amount", "types": ["int"], "pct": 1.0}]}]
        self.assertEqual([s["name"] for s in sc.pick_relevant("list candidates by skill", schemas)], ["candidates"])
        self.assertEqual([s["name"] for s in sc.pick_relevant("sort by experience years and skills", schemas)], ["candidates"])
        self.assertEqual(sc.pick_relevant("what is the weather", schemas), [])
        self.assertIn("candidates", sc.render("write an api for candidates", schemas))
        self.assertEqual(sc.render("write a poem", schemas), "")

    def test_size_is_capped(self):
        many = [{"path": f"field_{i}", "types": ["string"], "pct": 1.0} for i in range(30)]
        schemas = [{"name": f"coll{i}", "namespace": "x", "count": 5, "fields": many} for i in range(4)]
        q = " ".join(f"coll{i}" for i in range(4))
        self.assertLessEqual(len(sc.render(q, schemas)), sc.MAX_CHARS + 2)


if __name__ == "__main__":
    unittest.main()
