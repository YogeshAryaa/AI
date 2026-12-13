"""Deterministic evidence-grounded composition (the always-available baseline; also the safety fallback)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.evidence.citation_manager import format_ref
from app.evidence.context_processor import EvSentence
from app.nlg.fallback_templates import join_names, opener, tmpl


@dataclass
class Composed:
    text: str
    used: list[EvSentence]
    derived: list[float] = field(default_factory=list)


def _fmt(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def compose(answer_type: str, language: str, tone: str, sentences: list[EvSentence],
            subject_order: list[str] | None = None) -> Composed:
    if answer_type == "comparison" and len(sentences) >= 2:
        return _comparison(language, sentences, subject_order or [])
    if answer_type == "bullet_list":
        return Composed("\n".join(f"- {s.text}" for s in sentences), sentences)
    if answer_type == "step_by_step":
        return Composed("\n".join(f"{i}. {s.text}" for i, s in enumerate(sentences, 1)), sentences)
    kind = answer_type if answer_type in ("explanation", "summary") else "direct"
    return Composed(opener(kind, language, tone) + " ".join(s.text for s in sentences), sentences)


def _comparison(language: str, sentences: list[EvSentence], names: list[str]) -> Composed:
    lines = [tmpl(language, "comparison_header")]
    for n, s in zip(names or [f"#{i + 1}" for i in range(len(sentences))], sentences):
        lines.append(f"- {n}: {s.text}")
    derived: list[float] = []
    if len(sentences) == 2 and len(names) == 2:
        na = [n for n in sentences[0].numbers if not n.is_year]
        nb = [n for n in sentences[1].numbers if not n.is_year]
        if len(na) == 1 and len(nb) == 1 and (na[0].unit, na[0].currency) == (nb[0].unit, nb[0].currency):
            d = nb[0].value - na[0].value
            if abs(d) < 1e-12:
                lines.append(tmpl(language, "same").format(a=names[0], b=names[1]))
            else:
                shown = re.sub(r"\d[\d,]*(?:\.\d+)?", _fmt(abs(d)), nb[0].raw, count=1)
                lines.append(tmpl(language, "diff").format(
                    a=names[0], b=names[1], d=shown, direction=tmpl(language, "higher" if d > 0 else "lower")))
                derived.append(abs(d))
    return Composed("\n".join(lines), sentences, derived)


def discrepancy_report(language: str, conflicts: list[dict]) -> Composed:
    seen, items, used = set(), [], []
    for c in conflicts:
        for s in (c["a"], c["b"]):
            if id(s) not in seen:
                seen.add(id(s))
                items.append(f"- {s.text} {format_ref(s)}")
                used.append(s)
    return Composed(tmpl(language, "discrepancy").format(items="\n".join(items)), used)


def insufficient(language: str, missing: list[str]) -> str:
    detail = tmpl(language, "insufficient_detail").format(missing=join_names(missing, language)) if missing else ""
    return tmpl(language, "insufficient").format(detail=detail)


def missing_subject(language: str, found: list[str], missing: list[str]) -> str:
    return tmpl(language, "missing_subject").format(found=join_names(found, language) or "-",
                                                    missing=join_names(missing, language))
