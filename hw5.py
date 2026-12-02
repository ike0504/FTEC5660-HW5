#!/usr/bin/env python3
"""FTEC5660 HW5 starter: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() (YOUR CODE) starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

You write the part marked ### YOUR CODE HERE. You may also change
INITIAL_INSTRUCTIONS and answer(). Everything below the line
"Everything below is provided" is ready to use: read it to see what the
helpers do.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 16        # questions answered at the same time

# The analyst's first instructions. Deliberately plain and desk-agnostic:
# the loop discovers the house style from learn.json / check.json at run time.
INITIAL_INSTRUCTIONS = (
    "You are an analyst at an equity research desk. You answer short questions "
    "about a company's annual report, using its table and its notes.\n"
    "Find the exact row the question names, and read that row's values for the "
    "years in the question. A figure in parentheses is negative. Amounts are in "
    "the units stated in the table or its notes.\n"
    "Do the arithmetic exactly and keep the sign of the result."
)

# The reply format is added after the instructions on every call. The model
# returns the arithmetic it used; Python evaluates it with calc(), so a slip
# in long division does not become a wrong number.
ANSWER_FORMAT = """
Reply with JSON only:
{"formula": "<arithmetic using only numbers and + - * / ( ) **>",
 "answer": <a number>}
The formula must use the numbers of the table (no cell names) and must
reproduce the answer. Give amounts in the units of the table (no $ or commas)
and percentages as a number (12.5 means 12.5%). Do not round to fewer than 4
decimals."""


_FORMULA_CHARS = str.maketrans({"×": "*", "✕": "*", "·": "*", "÷": "/",
                                "−": "-", "–": "-", "—": "-", "\u00a0": " "})


def _eval_formula(formula: Any) -> float | None:
    """Evaluate a formula the model wrote, or None if it is not arithmetic."""
    if not isinstance(formula, str):
        return None
    text = formula.translate(_FORMULA_CHARS).replace("^", "**")
    text = re.sub(r"[\s,$%]", "", text)
    if not text:
        return None
    # calc() allows abs() and round(); strip those names, then insist that
    # nothing but arithmetic is left (no cell names, no variables).
    if not re.fullmatch(r"[0-9eE+\-*/().]+", re.sub(r"\b(?:abs|round)\b", "", text)):
        return None
    return calc(text)


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    """Answer ONE question with the given instructions; return a number.

    Program-aided (PAL): the model reads the table and writes the formula, and
    calc() does the arithmetic. One call per question. If the reply cannot be
    parsed, one cheaper retry is made; the budget allows 5 calls per question.
    """
    user = item["report"] + "\n\nQUESTION: " + item["question"]
    reply = ask(llm, instructions + "\n" + ANSWER_FORMAT, user)
    value = _value_from_reply(reply)
    if value is None:
        # One patient retry: a rate-limited call returns an empty reply, and a
        # rare malformed JSON reply is worth a second, shorter attempt.
        time.sleep(0.5 + random.random())
        retry = ("Reply with JSON only: {\"answer\": <a number>}. "
                 "Give the exact number without rounding.")
        value = _value_from_reply(ask(llm, instructions + "\n" + retry, user))
    return value


def _value_from_reply(reply: Any) -> float | None:
    data = parse_json(reply or "")
    if not data:
        return None
    exact = _eval_formula(data.get("formula"))
    stated = to_float(data.get("answer"))
    if exact is None:
        return stated
    if stated is not None and not re.search(r"[+\-*/]", str(data.get("formula"))):
        return stated          # a bare number in "formula" carries no arithmetic
    return exact


# ---------------------------------------------------------------------------
# Helpers for the loop (all above the graded line).
# ---------------------------------------------------------------------------

KEEP_MARGIN = 1.0          # a rewrite must beat the incumbent by this much (%)
PROBE_PER_KIND = 10        # learn questions used per question kind in the probe
MAX_INSTRUCTION_CHARS = 3500

_KINDS = ("change", "growth", "share", "by how much", "average", "ratio")

_CAND_LABELS = {
    "amount": "signed amount difference, X_later - X_earlier",
    "amount_abs": "absolute amount difference, |X_later - X_earlier|",
    "pct": "percentage change, (X_later - X_earlier) / |X_earlier| * 100",
    "pct_abs": "absolute percentage change",
    "avg_annual_pct": "total percentage change divided by the number of years",
    "cagr_pct": "compound annual growth rate, (X_later/X_earlier)^(1/n) - 1",
    "cagr_pct_abs": "absolute compound annual growth rate",
    "pp": "change in the share, in percentage points",
    "pp_abs": "absolute change in the share, in percentage points",
    "rel_pct": "relative change of the share, in percent",
    "share_pct_y2": "the share in the later year, in percent",
    "mean": "simple average of the two years' values",
    "ratio": "plain multiple, X / Y in the year asked",
    "ratio_pct": "the multiple expressed in percent",
}

# Preferred order per kind: earlier entries win ties.
_CAND_ORDER = {
    "change": ["pct", "amount", "pct_abs", "amount_abs"],
    "growth": ["cagr_pct", "avg_annual_pct", "pct", "amount", "cagr_pct_abs",
               "pct_abs", "amount_abs"],
    "share": ["pp", "rel_pct", "pp_abs", "share_pct_y2"],
    "by how much": ["amount", "pct", "amount_abs", "pct_abs"],
    "average": ["mean"],
    "ratio": ["ratio", "ratio_pct"],
}

_FORMULA_WORDS = {
    "amount": "X_later - X_earlier (a signed amount, in the table's units)",
    "amount_abs": "abs(X_later - X_earlier)",
    "pct": "(X_later - X_earlier) / abs(X_earlier) * 100",
    "pct_abs": "abs((X_later - X_earlier) / abs(X_earlier) * 100)",
    "avg_annual_pct": "((X_later - X_earlier) / abs(X_earlier) * 100) / n, "
                      "where n is the number of years between the two years",
    "cagr_pct": "((X_later / X_earlier) ** (1 / n) - 1) * 100, where n is the "
                "number of years between the two years",
    "cagr_pct_abs": "abs(((X_later / X_earlier) ** (1 / n) - 1) * 100)",
    "pp": "(X_later / Y_later - X_earlier / Y_earlier) * 100, i.e. the two "
          "shares differ by this many percentage points",
    "pp_abs": "abs((X_later / Y_later - X_earlier / Y_earlier) * 100)",
    "rel_pct": "((X_later / Y_later) / (X_earlier / Y_earlier) - 1) * 100, i.e. "
               "the relative growth of the share itself",
    "share_pct_y2": "X_later / Y_later * 100, the share in the later year",
    "mean": "(X_earlier + X_later) / 2",
    "ratio": "X / Y in the year the question asks about (a plain multiple)",
    "ratio_pct": "X / Y in the year asked, multiplied by 100",
}


def _kind(question: str) -> str:
    """The question kind, from its wording only (the wording is the same for
    every desk, so this is not a house style)."""
    q = (question or "").lower()
    if "as a share of" in q:
        return "share"
    if q.startswith("what was the change"):
        return "change"
    if q.startswith("what was the growth"):
        return "growth"
    if q.startswith("by how much"):
        return "by how much"
    if q.startswith("what was the average"):
        return "average"
    if q.startswith("what was the ratio"):
        return "ratio"
    return "change"


def _stratified(items: list[dict], per_kind: int) -> list[dict]:
    """A small sample with a few questions of every kind (seeded, stable)."""
    groups: dict[str, list[dict]] = {}
    for item in items:
        groups.setdefault(_kind(item["question"]), []).append(item)
    rng = random.Random(7)
    sample: list[dict] = []
    for kind in sorted(groups):
        bucket = list(groups[kind])
        rng.shuffle(bucket)
        sample.extend(bucket[:per_kind])
    return sample


_PROBE_FORMAT = """Reply with JSON only:
{"x1": <value of the row the question asks about, EARLIER year>,
 "x2": <value of that row, LATER year>,
 "y1": <value of the row named after "of"/"to", EARLIER year, else null>,
 "y2": <value of that row, LATER year, else null>,
 "n": <number of years between the two years>}
Rules: use the units of the table; a figure in parentheses is negative
((1,234) is -1234); write numbers, never strings. For a question about a single
year put that year's value in x2 (and y2) and 0 in n. For a question about two
years ("the average over 2018 and 2019") use both. n is 1 for 2018 to 2019 and
2 for 2017 to 2019."""


def _read_components(llm: Any, item: dict) -> dict | None:
    """One call: the numbers this question needs, as read from the table."""
    reply = ask(llm, "You extract numbers from annual-report tables. "
                     "You reply with JSON only.",
                item["report"] + "\n\nQUESTION: " + item["question"]
                + "\n\n" + _PROBE_FORMAT)
    data = parse_json(reply or "")
    out = {}
    for key in ("x1", "x2", "y1", "y2", "n"):
        value = to_float(data.get(key))
        out[key] = value
    if out["x2"] is None and out["x1"] is None:
        return None
    if out["x1"] is None:
        out["x1"] = out["x2"]
    if out["x2"] is None:
        out["x2"] = out["x1"]
    if not out["n"]:
        out["n"] = 1.0
    return out


def _readings(kind: str, c: dict) -> dict[str, float]:
    """Every sensible reading of one question, computed exactly in Python."""
    x1, x2, y1, y2, n = c["x1"], c["x2"], c["y1"], c["y2"], c["n"] or 1.0
    out: dict[str, float] = {}

    def put(name: str, value: float | None) -> None:
        if value is None:
            return
        if isinstance(value, float) and (value != value or value in (float("inf"),
                                                                    float("-inf"))):
            return
        out[name] = float(value)

    diff = None if x1 is None or x2 is None else x2 - x1
    pct = None
    if diff is not None and x1:
        pct = diff / abs(x1) * 100

    if kind in ("change", "by how much", "growth"):
        put("amount", diff)
        put("amount_abs", None if diff is None else abs(diff))
        put("pct", pct)
        put("pct_abs", None if pct is None else abs(pct))

    if kind == "growth":
        put("avg_annual_pct", None if pct is None else pct / n)
        if x1 and x2 and x1 > 0 and x2 > 0 and n:
            cagr = ((x2 / x1) ** (1.0 / n) - 1) * 100
            put("cagr_pct", cagr)
            put("cagr_pct_abs", abs(cagr))

    if kind == "share":
        if y1 and y2:
            s1, s2 = x1 / y1, x2 / y2
            put("pp", (s2 - s1) * 100)
            put("pp_abs", abs((s2 - s1) * 100))
            if s1:
                put("rel_pct", (s2 / s1 - 1) * 100)
            put("share_pct_y2", s2 * 100)

    if kind == "average":
        put("mean", (x1 + x2) / 2)

    if kind == "ratio":
        if y2:
            put("ratio", x2 / y2)
            put("ratio_pct", x2 / y2 * 100)
        elif y1:
            put("ratio", x1 / y1)
            put("ratio_pct", x1 / y1 * 100)

    return out


def _discover_style(llm: Any, learn: list[dict],
                    per_kind: int = PROBE_PER_KIND
                    ) -> tuple[dict[str, str], str]:
    """Learn, per question kind, which reading the desk's own answers support.

    The model only reads numbers off the table; every candidate reading is
    computed here with exact arithmetic and matched against the desk's answer.
    Returns ({kind: reading name}, evidence text for the optimizer).
    """
    sample = _stratified(learn, per_kind)
    readings: list[tuple[str, dict[str, float], float]] = []
    for item in sample:
        if llm.calls() >= MAX_CALLS - 400:      # keep room for the rounds
            break
        comps = _read_components(llm, item)
        if not comps:
            continue
        kind = _kind(item["question"])
        readings.append((kind, _readings(kind, comps), float(item["answer"])))

    style: dict[str, str] = {}
    lines = ["NUMERICAL EVIDENCE — for every question kind, how often each "
             "reading of the same table matches the desk's own number "
             "(learn.json, up to %d questions per kind):" % per_kind]
    for kind in _KINDS:
        rows = [(r, a) for k, r, a in readings if k == kind]
        if not rows:
            continue
        table = []
        best_name, best_hits, best_seen = "", -1.0, 0
        for name in _CAND_ORDER.get(kind, []):
            vals = [(r[name], a) for r, a in rows if name in r]
            if not vals:
                continue
            hits = sum(is_correct(v, a) for v, a in vals) / len(vals)
            table.append(f"{name} {sum(is_correct(v, a) for v, a in vals)}/{len(vals)}")
            if hits > best_hits:
                best_name, best_hits, best_seen = name, hits, len(vals)
        if best_name and best_hits >= 0.7 and best_seen >= 3:
            style[kind] = best_name
            verdict = f"-> the desk uses {best_name} ({_CAND_LABELS[best_name]})"
        elif best_name:
            verdict = (f"-> unclear (best {best_name} matches only "
                       f"{best_hits:.0%}); do not lock this kind down")
        else:
            verdict = "-> no reading could be computed"
        lines.append(f"- {kind}: " + "; ".join(table) + "  " + verdict)
    return style, "\n".join(lines)


def _style_instructions(style: dict[str, str]) -> str:
    """Turn the learned style into the instruction sheet the analyst follows."""
    head = (
        "You are an analyst at an equity research desk. You answer short "
        "questions about a company's annual report using its table and its notes. "
        "Every answer is ONE number.\n"
        "HOUSE STYLE — learned from the desk's own past answers. Follow it "
        "exactly; it overrides your own reading of the question's wording."
    )
    body = []
    slots = [
        ("change", '"What was the change in X from Y1 to Y2?"'),
        ("by how much", '"By how much did X increase/decrease from Y1 to Y2?"'),
        ("growth", '"What was the growth in X from Y1 to Y2?" (Y2 - Y1 = n years)'),
        ("share", '"How did X as a share of Y change from Y1 to Y2?"'),
        ("average", '"What was the average X over Y1 and Y2?"'),
        ("ratio", '"What was the ratio of X to Y in year Y?"'),
    ]
    n = 0
    for kind, label in slots:
        name = style.get(kind)
        if not name:
            continue
        n += 1
        body.append(f"{n}. {label} -> report {_FORMULA_WORDS[name]}.")
    fallback = (
        f"{n + 1}. Any other wording: take the most literal reading of the "
        "question and work only from the named row."
    )
    tail = (
        "\nRULES\n"
        "- Amounts in the units of the table, no $ and no thousands separators.\n"
        "- Percentages as a number: 12.5 means 12.5%.\n"
        "- Never round, and never round intermediate results: keep at least 4 "
        "decimals.\n"
        "- Keep the sign: a decrease is negative unless the rule above takes an "
        "absolute value. A figure in parentheses is negative.\n"
        "- If a base is negative, divide by its absolute value.\n"
        "- If the table's row is not the one named, use the notes to find it."
    )
    return head + "\n" + "\n".join(body + [fallback]) + tail


def _kind_table(*row_sets: list[dict]) -> str:
    """Accuracy per question kind, as text for the optimizer."""
    total: dict[str, list[int]] = {}
    for rows in row_sets:
        for row in rows or []:
            kind = _kind(row["question"])
            acc = total.setdefault(kind, [0, 0])
            acc[0] += int(row["correct"])
            acc[1] += 1
    parts = [f"{k} {v[0]}/{v[1]}" for k, v in sorted(total.items(),
                                                     key=lambda kv: kv[1][0] / max(kv[1][1], 1))]
    return "; ".join(parts)


def _mistake_text(row: dict, max_report: int = 1100) -> str:
    report = (row["report"] or "")[:max_report]
    return (f"--- {row['id']} [{_kind(row['question'])}]\n{report}\n\n"
            f"QUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"DESK ANSWER: {row['correct_answer']}")


def _pick_mistakes(wrong: list[dict], limit: int = 8) -> list[str]:
    """Mistakes of different kinds, taken in turn, worst kind first."""
    by_kind: dict[str, list[dict]] = {}
    for row in wrong:
        by_kind.setdefault(_kind(row["question"]), []).append(row)
    order = sorted(by_kind, key=lambda k: len(by_kind[k]), reverse=True)
    chosen: list[dict] = []
    depth = 0
    while len(chosen) < limit and any(len(v) > depth for v in by_kind.values()):
        for kind in order:
            if len(chosen) >= limit:
                break
            if len(by_kind[kind]) > depth:
                chosen.append(by_kind[kind][depth])
        depth += 1
    return [_mistake_text(row) for row in chosen]


OPT_SYSTEM = (
    "You are a senior analyst who maintains the instruction sheet used by an "
    "equity-research desk's question-answering assistant. You never see the desk "
    "itself: you infer its house style only from worked examples carrying the "
    "desk's official numbers. You reply with JSON only."
)


def _optimizer_prompt(best: str, evidence: str, kind_acc: str,
                      mistakes: list[str], variant: int) -> str:
    parts = [
        "An equity-research desk answers short questions about annual-report "
        "tables. Every answer is ONE number: an amount in the table's units, or a "
        "percentage written as a number (12.5 means 12.5%). The desk's house "
        "style is not written down: whether 'the change' is an amount or a "
        "percentage, whether a multi-year 'growth' is a total, an average per "
        "year or a compound annual rate, whether a share is quoted in percentage "
        "points or as a relative change, and whether values keep their sign.",
        "\nCURRENT INSTRUCTIONS:\n" + best,
    ]
    if evidence:
        parts.append("\n" + evidence)
    if kind_acc:
        parts.append("\nACCURACY OF THE CURRENT VERSION on held-out check "
                     "questions (by kind):\n" + kind_acc)
    if mistakes:
        parts.append("\nMISTAKES ON LAST QUARTER'S QUESTIONS — the desk's number "
                     "is the truth:\n\n" + "\n\n".join(mistakes))
    parts.append(
        "\nYOUR TASK\n"
        "Diagnose why the current instructions still fail, then write a better "
        "instruction sheet for the analyst.\n"
        "- Give one general rule per question kind, with the arithmetic in words: "
        "'change in X from Y1 to Y2 = (X_Y2 - X_Y1) / |X_Y1| * 100'.\n"
        "- Never write a rule about one company, one table or one question.\n"
        "- Do not round: answers keep at least 4 decimals. Never add a rounding "
        "rule; rounding has cost this desk many correct answers.\n"
        "- Keep the sign of the result, treat (123) as -123, and use |base| when "
        "the base is negative.\n"
        "- Keep what already works and change only what the evidence contradicts.\n"
        "- At most 2200 characters, plain text, no markdown fences, no preamble.\n"
        'Reply with JSON only: {"diagnosis": "<three sentences>", '
        '"instructions": "<the new instruction sheet>"}')
    if variant:
        parts.append("\nThis is alternative #%d: state the same rules in a "
                     "simpler, shorter form." % (variant + 1))
    return "\n".join(parts)


def _clean_instructions(text: str) -> str:
    """The instruction sheet out of the optimizer's reply; '' if unusable."""
    if not text:
        return ""
    data = parse_json(text)
    candidate = data.get("instructions") if isinstance(data, dict) else None
    if not isinstance(candidate, str) or len(candidate.strip()) < 80:
        candidate = re.sub(r"```[a-zA-Z]*", "", str(text)).strip()
    candidate = (candidate or "").strip()
    if len(candidate) < 80 or len(candidate) > MAX_INSTRUCTION_CHARS:
        return ""
    # The handout warns that a rewrite asking for rounding costs answers. Reject
    # such a rule sentence by sentence, so "never round, keep 4 decimals" passes.
    for sentence in re.split(r"(?<=[.!?])\s+|\n", candidate):
        low = sentence.lower()
        if "round" not in low:
            continue
        if re.search(r"\b(never|not|no|avoid|without|don't|do not)\b", low):
            continue
        if re.search(r"(decimal|integer|whole number|nearest)", low):
            return ""
    return candidate


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    """Your self-improving loop. Return (best instructions, history).

    ``learn`` and ``check`` are lists of answered questions: each item has
    "id", "report", "question" and "answer" (the desk's correct number).

    Useful helpers (provided below):
        score(llm, instructions, items)  -> (accuracy %, rows), one row per
            question: "id", "question", "report", "model_answer",
            "correct_answer", "correct" (1 or 0)
        mistake_text(row)  -> one wrong row as text for the optimizer
        ask(llm, system, user)  -> the model's reply as text

    Suggested steps (Tutorial 11, Part 3):
        1. score INITIAL_INSTRUCTIONS on learn and on check
        2. show some mistakes to llm_creative (your optimizer prompt) and
           ask for better instructions
        3. score the new instructions on check; keep them only if better
        4. repeat up to max_rounds times

    history: one dictionary per round, e.g.
        {"round": 1, "check_score": 71.0, "kept": True, "instructions": "..."}
    """
    ### YOUR CODE HERE
    history: list[dict] = []
    budget = MAX_CALLS - 80                      # never touch the call limit

    def left() -> int:
        return budget - llm.calls()

    # Round 0 — work out the house style numerically from learn.json, then
    # score that first version on the held-out check questions.
    style, evidence = _discover_style(llm, learn)
    best = _style_instructions(style) if style else INITIAL_INSTRUCTIONS
    if left() < len(check) + 20:
        return best, history
    best_check, best_rows = score(llm, best, check)
    history.append({"round": 0, "check_score": round(best_check, 1),
                    "kept": False, "instructions": best})

    learn_sample = _stratified(learn, 8)         # mistakes, a few of each kind
    stalls = 0
    for round_no in range(1, max(0, min(max_rounds, MAX_ROUNDS)) + 1):
        need = len(learn_sample) + 1 + len(check)
        if left() < need + 20:
            break
        learn_acc, learn_rows = score(llm, best, learn_sample)
        wrong = [row for row in learn_rows if not row["correct"]]
        kind_acc = _kind_table(learn_rows, best_rows)
        mistakes = _pick_mistakes(wrong, limit=8)

        # Sampling two candidates per round is worth it while the budget lasts.
        candidates: list[str] = []
        n_candidates = 2 if left() > need + len(check) + 30 else 1
        for variant in range(n_candidates):
            reply = ask(llm_creative, OPT_SYSTEM,
                        _optimizer_prompt(best, evidence, kind_acc, mistakes, variant))
            candidate = _clean_instructions(reply)
            if candidate and candidate != best and candidate not in candidates:
                candidates.append(candidate)

        if not candidates:
            history.append({"round": round_no,
                            "learn_score": round(learn_acc, 1),
                            "check_score": round(best_check, 1), "kept": False,
                            "instructions": best})
            stalls += 1
            if stalls >= 2 or best_check >= 97.0:
                break
            continue

        tested: list[tuple[float, str, list[dict]]] = []
        for candidate in candidates:
            if left() < len(check):
                break
            accuracy, rows = score(llm, candidate, check)
            tested.append((accuracy, candidate, rows))
        if not tested:
            break

        accuracy, candidate, rows = max(tested, key=lambda t: t[0])
        kept = accuracy > best_check + KEEP_MARGIN
        if kept:
            best, best_check, best_rows = candidate, accuracy, rows
            stalls = 0
        else:
            stalls += 1
        history.append({"round": round_no,
                        "learn_score": round(learn_acc, 1),
                        "check_score": round(accuracy, 1), "kept": kept,
                        "instructions": candidate})
        if best_check >= 97.0 or stalls >= 2:
            break

    return best, history


# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
