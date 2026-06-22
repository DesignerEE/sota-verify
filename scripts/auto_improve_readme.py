#!/usr/bin/env python3
"""Auto-improve harness for sota-verify README.

Uses DiffusionGemma (192.168.10.100:1235) for evaluation and pairwise judging.
The Improver role is filled by the caller (human or another LLM); this script
automates the noisy judge/evaluator parts of the loop.

Usage:
    python scripts/auto_improve_readme.py evaluate README.md \
        --rubric tasks/readme_rubric.md
    python scripts/auto_improve_readme.py judge baseline.md candidate.md \
        --rubric tasks/readme_rubric.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DIFFUSIONGEMMA_URL = "http://192.168.10.100:1235/v1/chat/completions"
DIFFUSIONGEMMA_MODEL = "nvidia/diffusiongemma-26B-A4B-it-NVFP4"
MAX_TOKENS = 256
TEMPERATURE = 0.0
TIMEOUT = 60


# ---------------------------------------------------------------------------
# DiffusionGemma API client
# ---------------------------------------------------------------------------

def call_diffusiongemma(
    prompt: str,
    max_tokens: int = MAX_TOKENS,
    temperature: float = TEMPERATURE,
    retries: int = 2,
) -> str:
    """Send a chat completion request to DiffusionGemma and return content."""
    payload = json.dumps({
        "model": DIFFUSIONGEMMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode()
    req = urllib.request.Request(
        DIFFUSIONGEMMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                data = json.loads(resp.read())
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                if not content.strip():
                    raise RuntimeError("DiffusionGemma returned empty content")
                return content
        except (urllib.error.URLError, TimeoutError) as e:
            last_error = e
            continue
        except Exception as e:
            last_error = e
            continue
    raise RuntimeError(f"DiffusionGemma call failed after {retries + 1} attempts: {last_error}")


def _repair_json(candidate: str) -> dict[str, Any]:
    """Try to fix common JSON errors: trailing commas and missing closing braces."""
    # Remove trailing commas before } or ]
    fixed = re.sub(r",\s*}", "}", candidate)
    fixed = re.sub(r",\s*]", "]", fixed)
    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass

    # Append missing closing braces based on depth.
    depth = 0
    in_string = False
    escape = False
    for ch in fixed:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
    while depth > 0:
        fixed += "}"
        depth -= 1
        try:
            return json.loads(fixed)
        except json.JSONDecodeError:
            continue
    return {}


def parse_json_response(text: str) -> dict[str, Any]:
    """Extract the outermost JSON object, balancing braces inside strings."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
        text = text.strip()

    start = text.find("{")
    if start == -1:
        return {}

    depth = 0
    in_string = False
    escape = False
    i = start
    while i < len(text):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
        i += 1

    candidate = text[start : i + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return _repair_json(candidate)


# ---------------------------------------------------------------------------
# Rubric parsing
# ---------------------------------------------------------------------------

def parse_rubric(path: str | Path) -> dict[str, dict[str, Any]]:
    """Parse criteria names, descriptions, and weights from rubric markdown."""
    text = Path(path).read_text(encoding="utf-8")
    criteria: dict[str, dict[str, Any]] = {}
    # Split on headings like "## Clarity (weight: 1.2)"
    sections = re.split(r"\n## ", text)
    for section in sections:
        header_match = re.match(r"^(\w[\w\s]*?)\s*\(weight:\s*([\d.]+)\)\n", section)
        if not header_match:
            continue
        name = header_match.group(1).strip()
        weight = float(header_match.group(2))
        body = section[header_match.end():]
        criteria[name] = {"weight": weight, "body": body.strip()}
    return criteria


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

EVAL_PROMPT = """\
You are a strict, critical documentation evaluator. Read the README and rubric,
then score each criterion from 1 to 10. Be tough: 10 means exceptional with no
room for improvement, 5 means acceptable but has clear gaps, 1 means absent or
misleading.

Return ONLY a single JSON object on one line, no preamble, no markdown fences:
{{"Clarity": 7, "Completeness": 8, "Actionability": 6, "Conciseness": 10, "Correctness": 10, "Structure": 9, "priority": "Actionability"}}

## RUBRIC
{rubric}

## README
{readme}"""


def evaluate(readme_path: str | Path, rubric_path: str | Path) -> dict[str, Any]:
    """Evaluate a README against the rubric using DiffusionGemma."""
    readme = Path(readme_path).read_text(encoding="utf-8")
    criteria = parse_rubric(rubric_path)
    if not criteria:
        raise ValueError("No criteria found in rubric")

    rubric_text = Path(rubric_path).read_text(encoding="utf-8")
    prompt = EVAL_PROMPT.format(rubric=rubric_text, readme=readme)

    raw = call_diffusiongemma(prompt, max_tokens=MAX_TOKENS, temperature=TEMPERATURE)
    parsed = parse_json_response(raw)
    # Support both flat {"Clarity": 7, ...} and nested {"scores": {...}} output.
    scores = parsed.get("scores", parsed) if isinstance(parsed, dict) else {}

    # Normalize and compute weighted total
    result: dict[str, Any] = {"raw_response": raw, "parsed": parsed, "criteria": {}}
    total_weighted = 0.0
    total_max = 0.0
    for name, info in criteria.items():
        weight = info["weight"]
        total_max += 10 * weight
        entry = scores.get(name, 5) if isinstance(scores, dict) else 5
        if isinstance(entry, (int, float)):
            entry = {"score": entry, "justification": ""}
        score = max(1, min(10, int(entry.get("score", 5))))
        total_weighted += score * weight
        result["criteria"][name] = {
            "score": score,
            "weight": weight,
            "justification": str(entry.get("justification", "")),
        }
    result["total_weighted"] = round(total_weighted, 2)
    result["total_max"] = round(total_max, 2)
    result["priority"] = str(parsed.get("priority", ""))
    result["fraction"] = round(total_weighted / total_max, 3) if total_max else 0
    return result


# ---------------------------------------------------------------------------
# Pairwise judge
# ---------------------------------------------------------------------------

def load_pairwise_judge() -> Any:
    """Import pairwise_judge.py from the auto-improve skill."""
    candidates = [
        Path(__file__).resolve().parent / "pairwise_judge.py",
        Path.home() / ".claude" / "skills" / "auto-improve" / "scripts" / "pairwise_judge.py",
    ]
    for module_path in candidates:
        if module_path.exists():
            spec = importlib.util.spec_from_file_location("pairwise_judge", module_path)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.pairwise_judge
    raise ImportError("Could not find pairwise_judge.py")


def judge(
    champion_path: str | Path,
    candidate_path: str | Path,
    rubric_path: str | Path,
) -> dict[str, Any]:
    """Position-bias-eliminated pairwise comparison using DiffusionGemma.

    Enforces the auto-improve 2-0 sweep rule: the candidate is kept only if it
    wins BOTH orderings. Any other outcome (including 1-0 with a tie) keeps the
    champion.
    """
    champion_text = Path(champion_path).read_text(encoding="utf-8")
    candidate_text = Path(candidate_path).read_text(encoding="utf-8")
    criteria = Path(rubric_path).read_text(encoding="utf-8")

    pairwise_judge = load_pairwise_judge()

    def llm_call(prompt: str) -> str:
        return call_diffusiongemma(prompt, max_tokens=MAX_TOKENS, temperature=TEMPERATURE)

    result = pairwise_judge(champion_text, candidate_text, criteria, llm_call=llm_call)

    # Enforce 2-0 sweep rule from the auto-improve skill.
    votes_match = re.search(r"cand=(\d+) champ=(\d+)", result.get("votes", ""))
    cand_votes = int(votes_match.group(1)) if votes_match else 0
    champ_votes = int(votes_match.group(2)) if votes_match else 0
    if cand_votes != 2:
        result["verdict"] = "keep_champion"
        result["why"] = f"not a 2-0 sweep ({result.get('votes')}); {result.get('why', '')}".strip()

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Auto-improve harness for sota-verify README"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser("evaluate", help="Score a README against the rubric")
    eval_parser.add_argument("readme", help="Path to README file")
    eval_parser.add_argument("--rubric", required=True, help="Path to rubric markdown")
    eval_parser.add_argument("--json", action="store_true", help="Output raw JSON")

    judge_parser = subparsers.add_parser("judge", help="Pairwise compare two README versions")
    judge_parser.add_argument("champion", help="Path to baseline/champion version")
    judge_parser.add_argument("candidate", help="Path to candidate version")
    judge_parser.add_argument("--rubric", required=True, help="Path to rubric markdown")
    judge_parser.add_argument("--json", action="store_true", help="Output raw JSON")

    args = parser.parse_args()

    if args.command == "evaluate":
        try:
            result = evaluate(args.readme, args.rubric)
        except Exception as e:
            print(f"Evaluation failed: {e}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"Weighted score: {result['total_weighted']} / {result['total_max']} ({result['fraction']})")
            print(f"Priority: {result['priority']}")
            for name, info in result["criteria"].items():
                print(f"  {name}: {info['score']}/10 (weight {info['weight']}) — {info['justification']}")
        return 0

    if args.command == "judge":
        try:
            result = judge(args.champion, args.candidate, args.rubric)
        except Exception as e:
            print(f"Judging failed: {e}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"Verdict: {result['verdict']} ({result['votes']}, margin {result['margin']})")
            print(f"Why: {result['why']}")
        return 0 if result["verdict"] == "keep_challenger" else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
