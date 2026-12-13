"""Orchestrates the full NLP + NLG flow. Accuracy before fluency; evidence before generation."""
from __future__ import annotations

import logging
import time
import uuid
from typing import Optional

from app.config import Settings, get_settings
from app.evidence.citation_manager import citations_for, source_ids
from app.evidence.context_processor import process_chunks
from app.evidence.contradiction import find_conflicts
from app.evidence.extractive_qa import Selection, select_comparison, select_direct
from app.evidence.sentence_ranker import rank_sentences
from app.evidence.span_ranker import SpanRanker
from app.evidence.verification import verify_text
from app.learning.feedback_logger import FeedbackStore
from app.memory.session_manager import SessionManager, build_store
from app.nlg import fallback_templates as ft
from app.nlg.generator import NLGGenerator
from app.nlg.grounded_composer import Composed, compose, discrepancy_report, insufficient, missing_subject
from app.nlg.output_validator import validate_generated
from app.nlg.response_planner import make_plan
from app.nlg.vocabulary import Delexicalizer, build_input_tokens
from app.nlp.entity_extraction import extract_entities, extract_numbers
from app.nlp.intent_classifier import IntentClassifier
from app.nlp.language_detection import detect_language, select_language
from app.nlp.normalization import normalize_text
from app.nlp.query_understanding import EVIDENCE_FREE, understand
from app.nlp.tokenization import word_tokens

log = logging.getLogger("nlpnlg.pipeline")
audit = logging.getLogger("nlpnlg.audit")
GRU_TYPES = {"direct": "direct", "numerical": "direct", "explanation": "explanation", "summary": "summary"}


class Pipeline:
    def __init__(self, settings: Optional[Settings] = None, generator: Optional[NLGGenerator] = None):
        self.s = s = settings or get_settings()
        t = s.thresholds
        self.ev_cfg, self.ver_cfg = t["evidence"], t["verification"]
        self.conf_w = t["confidence"]
        self.sessions = SessionManager(build_store(s.redis_url), t["session"]["ttl_seconds"],
                                       t["session"]["max_turns"], t["session"]["max_entities"])
        self.intent = IntentClassifier(s.active_dir("intent"), t["intent"]["min_confidence"], t["intent"]["oos_threshold"])
        self.span_ranker = SpanRanker(s.active_dir("span_ranker"))
        nlg = t.get("nlg", {})
        self.use_gru = bool(nlg.get("use_gru", True))
        self.generator = generator or NLGGenerator(s.active_dir("nlg") if self.use_gru else None,
                                                   nlg.get("max_generation_length", 48), nlg.get("beam_width", 1),
                                                   nlg.get("no_repeat_ngram", 3), s.tf_threads)
        self.max_input_len = s.models.get("nlg", {}).get("max_input_length", 48)
        self.feedback = FeedbackStore(s.db_path, s.retention_days)

    # ------------------------------------------------------------------ helpers
    def _confidence(self, relevance: float, cov: float, support: float, conflict: bool) -> float:
        w = self.conf_w
        c = w["w_relevance"] * min(relevance, 1) + w["w_coverage"] * min(cov, 1) + w["w_support"] * min(support, 1)
        return round(max(0.0, min(0.99, c * (0.5 if conflict else 1.0))), 2)

    def _extractive(self, kind: str, lang: str, tone: str, sents) -> Composed:
        return compose(kind if kind in ("explanation", "summary") else "direct", lang, tone, sents[:1] if kind == "direct" else sents)

    def _try_gru(self, kind: str, lang: str, tone: str, followup: bool, q: str, sents, warnings: list[str]):
        if not (self.use_gru and self.generator.available):
            return None
        dl = Delexicalizer()
        toks = build_input_tokens(lang, tone, followup, GRU_TYPES.get(kind, "direct"), " ".join(s.text for s in sents),
                                  q, dl, self.max_input_len)
        if not toks:
            warnings.append("gru_skipped:input_too_long")
            return None
        res = self.generator.generate(toks)
        if res is None:
            warnings.append("gru_unavailable")
            return None
        vr = validate_generated(res.tokens, res.finished, dl, lang, sents, self.ver_cfg)
        if vr.ok:   # completeness: every figure in the evidence sentences must survive
            want = {(n.value, n.unit) for s in sents for n in s.numbers}
            got = {(n.value, n.unit) for n in extract_numbers(vr.text)}
            if not want <= got:
                warnings.append("gru_candidate_rejected:incomplete")
                return None
            return vr.text
        warnings.append("gru_candidate_rejected:" + ";".join(vr.reasons)[:120])
        return None

    # ------------------------------------------------------------------ main
    def generate(self, req) -> dict:
        t0 = time.perf_counter()
        turn_id = "turn-" + uuid.uuid4().hex[:12]
        q = normalize_text(req.query)
        warnings: list[str] = []
        state = self.sessions.get_or_create(req.tenant_id, req.session_id)
        if not state.recent_turns and req.recent_turns:
            for t in req.recent_turns[-6:]:
                state.recent_turns.append({"role": t.role, "text": normalize_text(t.text)[:300]})
            users = [t for t in req.recent_turns if t.role == "user"]
            if users and not state.resolved_entities:
                seen = set()
                for e in extract_entities(normalize_text(users[-1].text)):
                    if e.key not in seen:
                        seen.add(e.key)
                        state.resolved_entities.append({"text": e.text, "key": e.key})
        supported = self.s.supported_languages
        det = detect_language(q)
        th = self.s.thresholds["language"]
        lang, reason = select_language(req.language, det, state.language, supported, self.s.default_language,
                                       th["min_confidence"], th["short_message_tokens"], len(word_tokens(q)))
        if req.language not in ("auto", "") and req.language.lower() not in supported:
            warnings.append(f"unsupported_language_requested:{req.language}")
        ir = self.intent.classify(q)
        qu = understand(q, lang, ir, state, req.answer_type)

        text, used, derived, discrepancies = "", [], [], []
        method, faith, selection = "template", "not_applicable", None
        relevance = cov = support = 0.0
        conflicts: list = []
        plan: dict

        if not qu.requires_context and req.answer_type in ("auto", "conversational"):
            plan = make_plan(qu, req.tone, None, [])
            text = ft.tmpl(lang, qu.intent)
            relevance = cov = support = 1.0
        else:
            ev = process_chunks(req.retrieved_chunks, self.ev_cfg["max_chunks"], self.ev_cfg["max_chunk_chars"])
            if ev.stats["suspicious"]:
                warnings.append("instruction_like_text_in_retrieved_chunks_ignored")
            ranked = rank_sentences(qu.effective_query, ev.sentences)
            is_cmp = qu.intent == "comparison" or qu.answer_type == "comparison"
            if is_cmp and len(qu.subjects) < 2:
                selection = Selection("insufficient")
                plan = make_plan(qu, req.tone, None, [])
                found = ft.join_names([s["text"] for s in qu.subjects], lang) or "it"
                text, method, faith = ft.tmpl(lang, "need_second_subject").format(found=found), "template", "insufficient_evidence"
            else:
                if is_cmp:
                    selection = select_comparison(ranked, qu.subjects, qu.topic_terms, self.ev_cfg)
                else:
                    relaxed = qu.answer_type in ("explanation", "summary", "bullet_list", "step_by_step")
                    k = self.ev_cfg["top_k_explanation"] if relaxed else self.ev_cfg["top_k_direct"]
                    selection = select_direct(ranked, qu.subjects, qu.effective_query, self.ev_cfg, k, relaxed)
                if selection.status == "ok":
                    top = max((r.score for r in ranked if any(r.sentence is s for s in selection.sentences)), default=0)
                    pool = [r.sentence for r in ranked if r.score >= self.ev_cfg["relative_score_keep"] * top
                            and r.coverage >= self.ev_cfg["min_term_coverage"] * 0.5]
                    sel_ids = {id(x) for x in selection.sentences}
                    conflicts = [c for c in find_conflicts(pool, self.ev_cfg["conflict_min_overlap"])
                                 if id(c["a"]) in sel_ids or id(c["b"]) in sel_ids]
                plan = make_plan(qu, req.tone, selection, conflicts)
                if selection.status == "missing_subjects":
                    text, faith = missing_subject(lang, selection.found, selection.missing), "insufficient_evidence"
                elif selection.status == "insufficient":
                    text, faith = insufficient(lang, selection.missing), "insufficient_evidence"
                elif conflicts:
                    comp = discrepancy_report(lang, conflicts)
                    text, used, method, faith = comp.text, comp.used, "grounded_composer", "conflicting_evidence"
                    discrepancies = [{"reason": c["reason"], "values": [c["a"].text, c["b"].text],
                                      "citations": citations_for([c["a"], c["b"]])} for c in conflicts]
                    relevance, cov, support = selection.relevance, selection.coverage, 1.0
                else:
                    kind = plan["answer_type"]
                    sents = selection.sentences
                    if kind == "comparison":
                        order = [s["text"] for s in qu.subjects]
                        comp = compose("comparison", lang, req.tone, [selection.per_subject[n] for n in order], order)
                        text, used, derived, method = comp.text, comp.used, comp.derived, "grounded_composer"
                    else:
                        gtxt = self._try_gru(kind, lang, req.tone, qu.is_followup, q, sents, warnings)
                        if gtxt:
                            text, used, method = gtxt, sents, "gru_attention"
                        else:
                            comp = compose(kind, lang, req.tone, sents if kind != "direct" and kind != "numerical" else sents[:1])
                            text, used, method = comp.text, comp.used, "grounded_composer"
                    # final claim validation: nothing unsupported may leave the service
                    vr = verify_text(text, used, self.ver_cfg["min_token_overlap"], self.ver_cfg["min_tfidf_similarity"], set(derived))
                    faith = "evidence_supported"
                    if not vr.all_supported:
                        warnings.append("unsupported_claims_removed:" + ";".join(c.text[:40] for c in vr.claims if not c.supported))
                        comp = self._extractive("direct", lang, req.tone, used)
                        text, used, method, derived = comp.text, comp.used, "extractive_fallback", []
                        vr = verify_text(text, used, self.ver_cfg["min_token_overlap"], self.ver_cfg["min_tfidf_similarity"])
                        faith = "evidence_supported" if vr.all_supported else "insufficient_evidence"
                        if faith != "evidence_supported":
                            text = insufficient(lang, [])
                            used = []
                    relevance, cov, support = selection.relevance, selection.coverage, vr.support_rate

        conf = self._confidence(relevance, cov, support, bool(conflicts)) if (used or not qu.requires_context) else 0.0
        atype = plan["answer_type"]
        needs = atype in ("clarifying_question", "insufficient_evidence")
        self._update_session(state, req, qu, lang, q, text, used)
        resp = {
            "turn_id": turn_id, "session_id": req.session_id, "answer": text,
            "detected_language": det.language, "response_language": lang,
            "language_confidence": round(det.confidence, 2), "language_selection_reason": reason,
            "intent": qu.intent, "intent_confidence": round(ir.confidence, 2), "answer_type": atype,
            "citations": citations_for(used), "confidence_score": conf, "faithfulness_status": faith,
            "generation_method": method, "needs_clarification": needs, "discrepancies": discrepancies,
            "derived_values": [f"{d:g}" for d in derived], "warnings": warnings,
            "query_understanding": qu.public(), "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
        try:
            self.feedback.log_turn(turn_id, req.tenant_id or "default", req.session_id, q, lang, qu.intent, atype,
                                   [u.text for u in used], source_ids(used), text, method, faith)
        except Exception as exc:  # feedback logging must never break answering
            log.error("turn logging failed: %s", type(exc).__name__)
        audit.info("audit turn_id=%s session=%s lang=%s intent=%s type=%s method=%s faith=%s conf=%s ms=%s",
                   turn_id, hash(req.session_id) & 0xFFFF, lang, qu.intent, atype, method, faith, conf, resp["latency_ms"])
        return resp

    def _update_session(self, state, req, qu, lang, q, answer, used) -> None:
        state.language, state.tone = lang, req.tone
        subj = qu.subjects or qu.entities
        if subj:
            merged, seen = [], set()
            for e in subj + state.resolved_entities:
                if e["key"] not in seen:
                    seen.add(e["key"])
                    merged.append(e)
            state.resolved_entities = merged
        if qu.topic_terms:
            state.current_topic = " ".join(qu.topic_terms[:3])
        state.recent_turns += [{"role": "user", "text": q[:300]}, {"role": "assistant", "text": answer[:300]}]
        state.last_verified_sources = source_ids(used)
        state.conversation_summary = (f"topic={state.current_topic}; "
                                      f"entities={[e['text'] for e in state.resolved_entities[:5]]}")
        self.sessions.save(state)

    # ------------------------------------------------------------------ status
    def delete_session(self, tenant_id, session_id) -> bool:
        return self.sessions.delete(tenant_id, session_id)

    def model_info(self) -> dict:
        g = self.generator
        return {
            "intent": {"loaded": self.intent.loaded, "version": self.intent.version,
                       "mode": "sklearn_tfidf" if self.intent.loaded else "rules_and_keywords_fallback"},
            "nlg": {"gru_available": g.available, "gru_loaded_in_memory": g.loaded, "version": g.version,
                    "error": g.load_error, "fallback": "deterministic grounded composer"},
            "span_ranker": "trained" if self.span_ranker.model is not None else "heuristic",
            "session_store": self.sessions.store.name,
            "manifest": self.s.read_manifest(),
        }

    def ready(self) -> dict:
        checks = {"session_store": self.sessions.ping(), "feedback_db": self.feedback.writable()}
        return {"ready": all(checks.values()), "checks": checks}

    def close(self) -> None:
        self.generator.unload()
        self.sessions.store.close()
