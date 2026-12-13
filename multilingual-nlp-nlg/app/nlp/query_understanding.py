"""Structured query representation + deterministic follow-up / pronoun resolution.

Follow-up resolution is rule based (pronoun markers + last resolved entities). It is not coreference
resolution; when in doubt the pipeline asks for clarification instead of guessing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from app.memory.memory_models import SessionState
from app.nlp.entity_extraction import Entity, extract_entities
from app.nlp.intent_classifier import IntentResult
from app.nlp.tokenization import content_terms, word_tokens

_PRONOUNS = {"it", "its", "them", "same", "इसे", "उसे", "इसकी", "उसकी", "इसका", "उसका", "इसके", "उसके", "isse", "usse",
             "iska", "uska", "iski", "uski", "ise", "wahi", "वही"}
_FOLLOW_START = re.compile(r"^\s*(and|also|what about|how about|aur|और|iske baad|uske baad)\b", re.I)
_FRAMING = set("""show tell give display compare comparison list summarize summarise explain describe define what about
and also with versus""".split())

INTENT_TO_ANSWER_TYPE = {
    "greeting": "conversational", "farewell": "conversational", "out_of_scope": "conversational",
    "clarification": "conversational", "fact_lookup": "direct", "definition": "direct", "follow_up": "direct",
    "explanation": "explanation", "summary": "summary", "comparison": "comparison", "list_request": "bullet_list",
    "numerical": "numerical",
}
EVIDENCE_FREE = {"greeting", "farewell", "out_of_scope", "clarification"}


@dataclass
class QueryUnderstanding:
    intent: str
    intent_confidence: float
    language: str
    entities: list[dict]            # own entities of this query [{text,key}]
    subjects: list[dict]            # entities required in the evidence (own + resolved)
    answer_type: str
    requires_context: bool
    is_followup: bool
    topic_terms: list[str]
    effective_query: str
    resolved_from_session: list[str] = field(default_factory=list)

    def public(self) -> dict:
        return {"intent": self.intent, "language": self.language, "entities": [e["text"] for e in self.subjects],
                "answer_type": self.answer_type, "requires_context": self.requires_context,
                "is_followup": self.is_followup}


def _ent_dict(e: Entity) -> dict:
    return {"text": e.text, "key": e.key}


def understand(query: str, language: str, ir: IntentResult, state: Optional[SessionState],
               requested_type: str = "auto") -> QueryUnderstanding:
    own_entities = []
    seen = set()
    for e in extract_entities(query):
        if e.key not in seen:
            seen.add(e.key)
            own_entities.append(_ent_dict(e))
    toks = set(word_tokens(query))
    has_history = bool(state and (state.resolved_entities or state.recent_turns))
    pronoun = bool(toks & _PRONOUNS)
    is_follow = has_history and (pronoun or bool(_FOLLOW_START.match(query)) or ir.label == "follow_up"
                                 or (len(content_terms(query)) <= 2 and not own_entities and ir.label not in EVIDENCE_FREE))
    intent = ir.label
    prior = list(state.resolved_entities) if state else []
    subjects = list(own_entities)
    resolved: list[str] = []
    if is_follow and prior and intent not in EVIDENCE_FREE:
        if intent == "comparison" and len(own_entities) < 2:
            carry = [p for p in prior[:1] if p["key"] not in seen]
            subjects = carry + own_entities
            resolved = [c["text"] for c in carry]
        elif not own_entities:
            subjects = prior[:2]
            resolved = [c["text"] for c in subjects]
    own_terms = content_terms(query, extra_stop=_FRAMING)
    topic = list(own_terms)
    ent_words = {w for e in own_entities for w in word_tokens(e["text"])}
    topic = [t for t in topic if t not in ent_words]
    if is_follow and state and state.current_topic and not topic:
        topic = state.current_topic.split()
    eff = query + (" " + " ".join(topic) if (is_follow and topic and not set(topic) <= set(content_terms(query))) else "")
    atype = requested_type if requested_type not in ("auto", "", None) else INTENT_TO_ANSWER_TYPE.get(intent, "direct")
    if intent == "comparison" and requested_type == "auto":
        atype = "comparison"
    return QueryUnderstanding(intent, ir.confidence, language, own_entities, subjects, atype,
                              intent not in EVIDENCE_FREE, bool(is_follow), topic, eff, resolved)
