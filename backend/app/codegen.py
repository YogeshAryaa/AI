"""Check generated code before the user copies it, and ask the model to fix a broken block once.

Only checks that are completely safe on a server are done: Python is parsed with ast.parse and JSON with json.loads.
Nothing is ever executed, imported or run. JavaScript/SQL/shell blocks are not checked (there is no safe parser in the
standard library); they pass through untouched.

A small local model writes code with a syntax error often enough that one automatic correction pass is worth its cost, and
it costs nothing when the code is fine (the check takes microseconds).
"""
from __future__ import annotations

import ast
import json
import re
import textwrap
from dataclasses import dataclass

_FENCE = re.compile(r"```([A-Za-z0-9_+#.-]*)[ \t]*\n(.*?)```", re.S)
_PY = {"python", "py", "python3"}
MAX_CHECK_CHARS = 60_000


@dataclass
class Problem:
    lang: str
    message: str
    code: str
    line: int | None = None


def extract_blocks(text: str) -> list[tuple[str, str]]:
    """[(language, code)] for every closed ``` block."""
    return [(m.group(1).lower(), m.group(2)) for m in _FENCE.finditer(text or "")]


def has_unclosed_fence(text: str) -> bool:
    """An odd number of ``` lines: the answer stopped in the middle of a code block (usually the length limit)."""
    return len(re.findall(r"^[ \t]*```", text or "", re.M)) % 2 == 1


def _looks_like_session(code: str) -> bool:
    first = next((l for l in code.splitlines() if l.strip()), "")
    return first.lstrip().startswith((">>>", "$ ", "In [", "% "))


def check_block(lang: str, code: str) -> Problem | None:
    """A Problem if this block is certainly broken, else None."""
    if len(code) > MAX_CHECK_CHARS or not code.strip():
        return None
    if lang in _PY:
        if _looks_like_session(code) or len([l for l in code.splitlines() if l.strip()]) < 2:
            return None
        try:
            ast.parse(textwrap.dedent(code))
        except SyntaxError as e:
            return Problem("python", f"{type(e).__name__}: {e.msg}", code, e.lineno)
        except (ValueError, RecursionError, MemoryError):
            return None
    elif lang == "json":
        try:
            json.loads(code)
        except ValueError as e:
            return Problem("json", f"invalid JSON: {e}", code, getattr(e, "lineno", None))
    return None


def find_problems(text: str) -> list[Problem]:
    return [p for lang, code in extract_blocks(text) if (p := check_block(lang, code))]


def repair_messages(question: str, problem: Problem) -> list[dict]:
    where = f" (line {problem.line})" if problem.line else ""
    return [
        {"role": "system", "content": (
            f"You fix {problem.lang} code that has a syntax error. Return ONLY the complete corrected code in one fenced "
            f"```{problem.lang} block. Keep the behaviour, names and structure; change only what is needed. No explanation.")},
        {"role": "user", "content": (
            f"The request was: {question[:600]}\n\nThis code has an error{where}: {problem.message}\n\n"
            f"```{problem.lang}\n{problem.code[:12000]}\n```")},
    ]


def first_block(text: str, lang: str) -> str | None:
    """The first code block of the given language in a reply (for the repair answer)."""
    want = _PY if lang == "python" else {lang}
    for blang, code in extract_blocks(text):
        if blang in want or (not blang and lang == "python"):
            return code
    blocks = extract_blocks(text)
    return blocks[0][1] if blocks else None


def correction_note(problem: Problem, fixed: str | None) -> str:
    """Text appended to the answer after the stream ended."""
    if fixed is not None:
        return (f"\n\n---\n**Corrected version.** The code above had a syntax error ({problem.message}"
                f"{f', line {problem.line}' if problem.line else ''}). Use this one:\n\n```{problem.lang}\n{fixed.rstrip()}\n```\n")
    return (f"\n\n---\n**Check before using:** the {problem.lang} code above did not pass a syntax check ({problem.message}"
            f"{f', line {problem.line}' if problem.line else ''}) and an automatic fix was not possible.\n")


def truncation_note() -> str:
    return "\n\n---\n**The answer was cut off** at the length limit (a code block is still open). Reply \"continue\" to get the rest.\n"
