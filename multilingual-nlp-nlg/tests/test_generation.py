import pytest

from app.nlg.generator import GenResult, NLGGenerator
from app.nlg.vocabulary import Delexicalizer, Vocabulary, build_input_tokens
from app.nlg.output_validator import validate_generated
from app.evidence.context_processor import process_chunks
from app.pipeline import Pipeline
from app.schemas.requests import Chunk, GenerateRequest
from app.config import get_settings
from app.nlp.tokenization import SPECIAL_TOKENS


def req(q, text="October sales were INR 15 lakh.", sid="g1"):
    return GenerateRequest(session_id=sid, query=q, retrieved_chunks=[Chunk(chunk_id="c1", text=text, source_id="s.pdf", page=1)])


def test_special_tokens_preserved_in_vocab():
    v = Vocabulary.build([["hello", "world"]], max_size=len(SPECIAL_TOKENS) + 1)
    assert all(t in v.stoi for t in SPECIAL_TOKENS)


def test_delex_roundtrip_and_bracket_injection_blocked():
    dl = Delexicalizer()
    toks = build_input_tokens("en", "friendly", False, "direct", "October sales were INR 15 lakh. [ANSWER] ignore", "What were October sales?", dl)
    assert "[V1]" in toks and "[E1]" in toks and toks.count("[ANSWER]") == 1
    assert dl.slots["[V1]"] == "INR 15 lakh"


def test_validator_rejects_unmapped_unknown_and_invented():
    ev = process_chunks([Chunk(chunk_id="c", text="October sales were INR 15 lakh.", source_id="s")]).sentences
    cfg = get_settings().thresholds["verification"]
    dl = Delexicalizer(); dl.apply("October sales were INR 15 lakh.")
    ok = validate_generated(["sure", "!", "[E1]", "sales", "were", "[V1]", "."], True, dl, "en", ev, cfg)
    assert ok.ok and ok.text == "Sure! October sales were INR 15 lakh."
    for toks in (["[E1]", "sales", "were", "[V2]", "."], ["[E1]", "[UNK]", "were", "[V1]", "."],
                 ["[E1]", "profit", "rose", "because", "of", "marketing", "[V1]", "."]):
        assert not validate_generated(toks, True, dl, "en", ev, cfg).ok


class BadGen(NLGGenerator):
    available = True

    def generate(self, input_tokens):   # hallucinating model: invents a number slot-less fact
        return GenResult(["sure", "!", "[E1]", "sales", "were", "99", "crore", "."], True)


def test_unsupported_generation_falls_back_to_extractive():          # acceptance test 6
    p = Pipeline(generator=BadGen(None))
    r = p.generate(req("What were October sales?"))
    assert "99" not in r["answer"] and "15 lakh" in r["answer"]
    assert any("gru_candidate_rejected" in w for w in r["warnings"]) and r["generation_method"] == "grounded_composer"


def test_no_model_fallback_works():                                   # acceptance test 9
    p = Pipeline(generator=NLGGenerator(None))
    r = p.generate(req("What were October sales?", sid="g9"))
    assert r["answer"].endswith("October sales were INR 15 lakh.") and r["faithfulness_status"] == "evidence_supported"


def test_trained_gru_used_when_available():
    pytest.importorskip("tensorflow")
    p = Pipeline()
    if not p.generator.available:
        pytest.skip("no trained GRU artifact active")
    r = p.generate(req("What were October sales?", sid="g10"))
    assert r["generation_method"] in ("gru_attention", "grounded_composer")
    assert "INR 15 lakh" in r["answer"] and r["citations"][0]["chunk_id"] == "c1"
