from app.config import get_settings
from app.nlp.intent_classifier import IntentClassifier
from app.nlp.similarity import is_duplicate_query, most_similar

clf = IntentClassifier(get_settings().active_dir("intent"))


def test_rules():
    assert clf.classify("hello").label == "greeting"
    assert clf.classify("bye").label == "farewell"
    assert clf.classify("compare october with november").label == "comparison"
    assert clf.classify("summarize the report").label == "summary"


def test_model_loaded_and_confidence_bounds():
    assert clf.loaded
    r = clf.classify("what were october sales")
    assert 0.0 <= r.confidence <= 1.0 and r.label in ("fact_lookup", "numerical")


def test_imperative_lookup_not_misread():
    assert clf.classify("Show July cost.").label not in ("greeting", "comparison")


def test_similarity():
    assert is_duplicate_query("What were October sales?", "what were october sales")
    idx, score = most_similar("october sales", ["weather today", "sales in october", "hello"])[0]
    assert idx == 1 and score > 0.3
