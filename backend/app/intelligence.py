"""Task-aware intelligence helpers for routing, prompt building and answer quality.

This module does not change model weights. It improves the application harness:
task classification, provider selection hints, compact task-specific instructions and skill injection
sized to the model that will actually answer.
"""
from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

from . import dataset_formats, skill_registry

# --------------------------------------------------------------------------- task classification
# Things that can only be code: a fence, a stack trace, a file name, an install command.
_HARD = re.compile(
    r"(```|\bdef\s+\w+\s*\(|\bfunction\s*\(|=>\s*[{(]|\btraceback\b|\bstack\s?trace\b|\bnpm\s+(?:install|run)\b|\bpip\s+install\b|"
    r"\.(?:py|js|jsx|ts|tsx|java|go|rs|sql|html|css|sh|php|rb|cpp|ipynb|ps1)\b)", re.I)
_TRACE = re.compile(r"\b[A-Z][A-Za-z]+(?:Error|Exception)\b")  # TypeError, NullPointerException
# Language / framework / tool names. In an IT-staffing company these also appear in business questions
# ("Python developer salary"), so they only count when no staffing/HR words are present.
_LANG = re.compile(
    r"(?:\b(?:python|javascript|typescript|java|golang|rust|kotlin|php|ruby|bash|powershell|sql|html|css|jsx|tsx|react|angular|vue|"
    r"svelte|node\.?js|next\.?js|fastapi|django|flask|dotnet|mongodb|mongo|postgres(?:ql)?|mysql|sqlite|redis|docker|kubernetes|"
    r"terraform|git|github|npm|numpy|pandas|ollama|pytest|webpack|vite|graphql)\b|(?<!\w)(?:c\+\+|c#)(?!\w))", re.I)
_STRONG_WORDS = re.compile(
    r"\b(debug|debugging|refactor|compile|compiler|algorithm|snippet|codebase|repository|regex|endpoint|script|scripting|"
    r"programming|source\s?code|code\s?review|pull\s?request|bug|syntax|runtime|backend|frontend|full.?stack|unit\s?tests?|"
    r"api\s?endpoint|sdk|crud)\b", re.I)
_VERBS = r"(?:write|create|make|generate|implement|develop|code|build|add|fix|likh\w*|bana\w*|chahiye|chahie|need|want|give\s+me)"
_ARTIFACTS = (r"(?:function|class|script|program|code|query|endpoint|component|module|snippet|bot|scraper|parser|regex|api|schema|"
              r"migration|algorithm|app|website|webpage|web\s?page|application|software|automation|cron|crud)")
_BUILD = re.compile(rf"\b{_VERBS}\b[^.?!\n]{{0,40}}\b{_ARTIFACTS}\b|\b{_ARTIFACTS}\b[^.?!\n]{{0,40}}\b{_VERBS}\b", re.I)
_SQL = re.compile(r"\bselect\b[\w\s*,.()]+\bfrom\b\s+\w+", re.I)
_NOT_CODE = re.compile(r"\b(code of (?:conduct|ethics)|dress code|zip ?code|pin ?code|promo code|postal code|area code|country code|"
                       r"discount code|coupon code|referral code|employee code|job code|colou?r code)\b", re.I)
_WEAK = re.compile(
    r"\b(function|class|error|errors|test|tests|api|database|query|website|app|deploy|deployment|component|module|validate|"
    r"parse|json|yaml|xml|server|bot|automate|automation|build|login)\b", re.I)
# Everyday staffing / HR / sales words. They cancel out loose code words ("job function", "class of employees").
_BUSINESS = re.compile(
    r"\b(candidates?|employees?|recruiters?|salary|salaries|payroll|leave|hiring|hire|hired|clients?|invoices?|placements?|resumes?|cv|"
    r"interviews?|policy|policies|bonus|onboarding|attendance|vacanc\w+|timesheets?|appraisal|staffing|vendors?|sales|marketing|"
    r"campaigns?|notice\s+period|manager|department|team|company|customers?)\b", re.I)
_REASONING = re.compile(
    r"\b(analy[sz]e|reason|compare|evaluate|architecture|design decision|trade.?off|strategy|root cause|why does|how does|derive|prove|"
    r"step.?by.?step|solve|calculate|plan|complex|deep dive|investigate)\b", re.I)
_CREATIVE = re.compile(
    r"\b(write a story|story|poem|kavita|kahani|shayari|script for a video|creative|brainstorm|slogan|tagline|"
    r"video script|youtube title|social post|ad copy|imagine|caption)\b", re.I)


def classify_task(question: str) -> str:
    """'coding' | 'reasoning' | 'creative' | 'general'.

    Settled as code by: a code fence, stack trace, file name, "write/create ... function|script|app" phrases, or two strong
    code words. Language names and single strong words count only when there are no staffing/HR words in the question, and
    loose words (function, class, error, build...) only when they clearly outnumber such words. So "Python script to parse
    resumes" is code, while "job function of a recruiter" and "Python developer salary" are not."""
    q = _NOT_CODE.sub(" ", (question or "").strip())
    if _HARD.search(q) or _TRACE.search(q) or _BUILD.search(q):
        return "coding"
    langs, strong = len(_LANG.findall(q)), len(_STRONG_WORDS.findall(q))
    business = len(_BUSINESS.findall(q))
    if strong >= 2 or ((langs or strong) and business == 0) or (_SQL.search(q) and business < 2):
        return "coding"
    if len(_WEAK.findall(q)) - 2 * business >= 3:
        return "coding"
    if _REASONING.search(q) or len(q) > 1200:
        return "reasoning"
    if _CREATIVE.search(q):
        return "creative"
    return "general"


# --------------------------------------------------------------------------- follow-up detection
_FOLLOW_UP = re.compile(
    r"\b(it|its|this|that|these|those|they|them|their|he|him|his|she|her|hers|there|then|same|also|more|another|else|other|"
    r"previous|above|earlier|former|latter|one|ones|"
    r"wo|woh|wahi|usko|uska|uski|uske|unka|unki|unke|unko|isko|iska|iski|iske|inka|inki|inke|inko|ye|yeh|phir|fir|bhi|"
    r"pehle|pichla|uske\s+baare|uske\s+baad)\b|"
    r"\b(what|how)\s+about\b|\band\s+(?:what|how|who|when|where|for|about)\b|^\s*(?:and|but|or|also|so|aur|lekin|ya)\b|"
    r"(?:वो|उसका|उसकी|उसके|इसका|इसकी|इसके|यह|ये|फिर|भी)", re.I)


def needs_condense(question: str) -> bool:
    """Does this message depend on the earlier conversation? If not, rewriting it with an AI call is a wasted round trip
    (several seconds on a local model). Very short messages and ones with pronouns/"and what about..." are rewritten;
    a self-contained question is searched as typed."""
    q = (question or "").strip()
    words = re.findall(r"\w+", q)
    if len(words) <= 3:
        return True
    return bool(_FOLLOW_UP.search(q))


# --------------------------------------------------------------------------- guidance text
_GRAVITAS_FALLBACK = (
    "- Ground before mutating: base changes on code you have actually been shown; do not assume file contents.\n"
    "- Stay in declared scope: change only what the request needs and name the files or functions touched.\n"
    "- Completion needs fresh evidence: say how the result should be verified; never claim a test or command passed unless it ran.\n"
    "- Never exact-retry a failure: diagnose the cause and change the approach.\n"
    "- Satisfy the acceptance contract: map each requirement to the code that meets it.\n"
    "- Say what cannot be verified: separate implemented, tested, untested and blocked work."
)

TASK_GUIDANCE = {
    "coding": (
        "\nCODING:\n"
        "- Give complete, executable, maintainable code in a fenced block with the language named; prefer the language and "
        "libraries already used in the question. Keep explanation short and put it after the code.\n"
        "- Use real names from the provided database schema or code; never invent fields, tables or APIs. If something needed is "
        "missing, state one reasonable assumption and continue, or ask one focused question when the design depends on it.\n"
        "- Handle validation, errors, edge cases and security (parameterised queries, no secrets in code, no unsafe eval).\n"
        "- You cannot read files or run commands in this chat: ask for the code or error you need, and never claim you ran or tested anything.\n"
        "ENGINEERING RULES (Gravitas):\n{rules}\n"
    ),
    "reasoning": (
        "\nANALYSIS:\n"
        "- Identify the actual question; separate facts from assumptions.\n"
        "- Consider relevant alternatives and edge cases, show the key rationale or calculation, and state uncertainty.\n"
        "- Lead with the conclusion, then a clear structured explanation. Never invent facts or citations.\n"
    ),
    "creative": (
        "\nCREATIVE:\n"
        "- Follow the requested audience, tone, format and length. Be specific and original, not generic.\n"
        "- Do not add facts, claims or slogans the user did not ask for.\n"
    ),
    "general": (
        "\nANSWER QUALITY:\n"
        "- Answer the actual question directly, accurately and at the right level of detail.\n"
        "- Distinguish known facts from estimates or assumptions; use an example when it really helps.\n"
    ),
}

TEMPERATURE = {"coding": 0.15, "reasoning": 0.25, "creative": 0.8, "general": 0.3}
MAX_TOKENS = {"coding": 3000, "reasoning": 2000, "creative": 1500, "general": 1500}


def temperature_for(profile: str) -> float:
    return TEMPERATURE.get(profile, 0.3)


def max_tokens_for(profile: str, doc: bool = False) -> int:
    return max(MAX_TOKENS.get(profile, 1500), 2500) if doc else MAX_TOKENS.get(profile, 1500)


def _gravitas_rules() -> str:
    """The six Gravitas invariants as one short line each, read from the installed skill (single source of truth)."""
    section = skill_registry.core_section("gravitas", "Six invariants")
    lines = []
    for raw in section.splitlines():
        m = re.match(r"^\s*\d+\.\s+\*\*(.+?)\*\*\s*(.*)$", raw)
        if m:
            title = m.group(1).strip().rstrip(".")
            first = re.split(r"(?<=[.!?])\s", m.group(2).strip(), maxsplit=1)[0]
            lines.append(f"- {title}. {first}"[:230])
    return "\n".join(lines) if len(lines) >= 4 else _GRAVITAS_FALLBACK


def guidance_static(profile: str) -> str:
    """The part of the instructions that never changes between requests of the same kind.
    Kept identical so a local model (Ollama) can reuse its cached prompt prefix."""
    text = TASK_GUIDANCE.get(profile, TASK_GUIDANCE["general"])
    return text.replace("{rules}", _gravitas_rules()) if "{rules}" in text else text


def guidance_for(profile: str, query: str = "", budget: int = skill_registry.DEFAULT_BUDGET, qvec: Any = None) -> str:
    """Static task guidance plus, when `query` is given, the matching skill excerpts."""
    base = guidance_static(profile)
    if query:
        extra = skill_registry.prompt_context(query, profile, budget=budget, qvec=qvec)
        if extra:
            base += "\n\n" + extra
    return base


# --------------------------------------------------------------------------- model awareness
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0", "ollama"}
_SIZE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*b(?![a-z])", re.I)


def is_local(provider: dict) -> bool:
    """Runs on this machine or a private server: marked trusted, a local host name, or Ollama's default port."""
    url = urlparse(str(provider.get("base_url", "")))
    return bool(provider.get("trusted")) or (url.hostname or "").lower() in _LOCAL_HOSTS or url.port == 11434


def model_params_b(provider: dict) -> float | None:
    """Parameter count in billions read from the model name ("qwen2.5-coder:7b" -> 7.0), if it has one."""
    m = _SIZE.search(str(provider.get("model", "")))
    return float(m.group(1)) if m else None


def skill_budget(provider: dict | None) -> int:
    """Characters of skill text worth sending to this provider. Local models read a prompt slowly, so small ones get little."""
    if not provider:
        return 3500
    if not is_local(provider):
        return 9000
    size = model_params_b(provider)
    if size is not None and size <= 4:
        return 1800
    if size is not None and size <= 14:
        return 3500
    return 4500


def example_budget(provider: dict | None) -> int:
    """Characters of solved examples worth sending to this provider (they cost prompt tokens, which a small local model reads slowly)."""
    if not provider:
        return 1500
    if not is_local(provider):
        return 4000
    size = model_params_b(provider)
    if size is not None and size <= 4:
        return 1200
    if size is not None and size <= 14:
        return 2500
    return 3500


def examples_text(examples: list[dict] | None, provider: dict | None) -> str:
    """Dataset examples for this provider. Examples from a dataset not cleared for online services (external_ok false)
    go only to providers marked trusted/local."""
    if not examples:
        return ""
    trusted = bool(provider and provider.get("trusted"))
    usable = [e for e in examples if trusted or e.get("external_ok")]
    return dataset_formats.render_examples(usable, example_budget(provider))


def fallback_messages(base_system: str, question: str, profile: str, provider: dict | None = None,
                      style: str = "", extra_context: str = "", qvec: Any = None,
                      examples: list[dict] | None = None) -> list[dict]:
    """Chat messages for the general-AI path, shaped for the provider that will answer.

    Order is chosen for prompt caching: instructions that never change come first, then the skill excerpts and the
    database context that depend on this question. `extra_context` (e.g. your collection schemas) is added only for
    providers marked trusted/local, so it never leaves your own machine."""
    system = base_system + guidance_static(profile) + style
    parts = []
    budget = skill_budget(provider)
    if budget > 0:
        skills = skill_registry.prompt_context(question, profile, budget=budget, qvec=qvec)
        if skills:
            parts.append(skills)
    if profile == "coding":
        shown = examples_text(examples, provider)
        if shown:
            parts.append(shown)
    if extra_context and provider and provider.get("trusted"):
        parts.append(extra_context)
    if parts:
        system += "\n\n" + "\n\n".join(parts)
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


# --------------------------------------------------------------------------- provider ranking
def model_score(provider: dict, profile: str) -> int:
    """Heuristic preference only; provider/model labels are not a quality benchmark."""
    model = str(provider.get("model", "")).lower()
    name = str(provider.get("name", "")).lower()
    text = f"{name} {model}"
    score = 0
    if profile == "coding":
        rules = [
            (("claude-opus", "claude-sonnet", "codex", "gpt-6", "gpt-5"), 100),
            (("qwen3-coder", "qwen2.5-coder", "deepseek-coder", "devstral", "codestral"), 96),
            (("deepseek-v3", "deepseek-r1", "gemini-2.5-pro", "gemini-3-pro"), 90),
            (("starcoder", "codegemma", "wizardcoder"), 84),
        ]
    elif profile == "reasoning":
        rules = [
            (("claude-opus", "gpt-6", "o1", "o3", "o4", "gpt-5"), 100),
            (("claude-sonnet", "gemini-2.5-pro", "gemini-3-pro", "deepseek-r1"), 96),
            (("deepseek-v3", "qwen3", "mistral-large"), 90),
            (("llama-3.3-70b", "llama3.3:70b"), 85),
        ]
    elif profile == "fast":
        rules = [
            (("flash", "mini", "lite", "8b", "3b", "small"), 100),
            (("groq", "cerebras"), 95),
            (("llama-3.3-70b", "qwen2.5:7b"), 80),
        ]
    else:
        rules = [
            (("claude-opus", "gpt-6", "gpt-5", "gemini-2.5-pro", "gemini-3-pro"), 100),
            (("claude-sonnet", "deepseek-v3", "deepseek-r1", "qwen3"), 94),
            (("llama-3.3-70b", "mistral-large"), 88),
            (("flash", "mini", "lite"), 78),
        ]
    for needles, value in rules:
        if any(n in text for n in needles):
            score = value
            break
    stats = provider.get("stats") or {}
    success, failure = int(stats.get("success", 0)), int(stats.get("failure", 0))
    total = success + failure
    if total:
        score += max(-5, min(3, round(4 * (success - failure) / total)))
    # Measured speed (time to first token, kept by llm.py) decides between otherwise equal models for quick tasks.
    ttft = stats.get("ttft_ms")
    if profile in ("fast", "grounded") and ttft:
        score += max(-10, min(10, round(10 - float(ttft) / 500)))
    return score


def rank_providers(providers: list[dict], profile: str) -> list[dict]:
    """Rank providers by task fit, then retain configured priority as a tie-breaker."""
    if profile not in {"coding", "reasoning", "fast", "balanced", "grounded", "general"}:
        profile = "balanced"
    return sorted(
        providers,
        key=lambda p: (-model_score(p, profile), int(p.get("priority", 100))),
    )
