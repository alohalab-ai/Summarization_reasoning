# -*- coding: utf-8 -*-
"""Self-consistency summarization with multi-sample selection."""
# -*- coding: utf-8 -*-
import os
import json
import time
from typing import Iterable, Optional, List, Dict, Tuple, Union

from tqdm import tqdm
from openai import AzureOpenAI
from openai._exceptions import OpenAIError

# =========================
# Configuration
# =========================
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "")

MAX_COMPLETION_TOKENS = int(os.getenv("MAX_COMPLETION_TOKENS", "1000"))
# Temperature for non-SC modes
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))

# PROMPT_MODE: base | extractive_abstractive | self_consistent
PROMPT_MODE = os.getenv("PROMPT_MODE", "self_consistent").lower()
assert PROMPT_MODE in {"base", "extractive_abstractive", "self_consistent"}, \
    "PROMPT_MODE must be 'base' or 'extractive_abstractive' or 'self_consistent'"
RUN_TAG = "SC" if PROMPT_MODE == "self_consistent" else ("EA" if PROMPT_MODE == "extractive_abstractive" else "BASE")

LOG_EVERY = int(os.getenv("LOG_EVERY", "40"))
PREVIEW_CHARS = int(os.getenv("PREVIEW_CHARS", "1000"))

# =========================
# Input datasets
# =========================
INPUT_FILES: List[Union[Dict[str, str], str]] = [
    {"path": r"./data/cnndm_test_100.json"},
    # {"path": r"./data/reddit_test_100.json"},
    # {"path": r"./data/samsum_test_100.json"},
    # {"path": r"./data/multinews_test_100.json"},
]

OUTPUT_DIR = r"./output/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def make_output_path(input_path: str) -> str:
    base = os.path.splitext(os.path.basename(input_path))[0]
    safe_deploy = (AZURE_OPENAI_DEPLOYMENT or 'model').replace(" ", "-").replace("/", "_").replace(":", "_")
    return os.path.join(OUTPUT_DIR, f"{base}_{safe_deploy}_{RUN_TAG}_pred.json")

# Azure OpenAI client
client = AzureOpenAI(
    api_version=AZURE_OPENAI_API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
)

# =========================
# Prompt templates
# =========================

BASE_USER_PROMPT_TEMPLATE = (
    "You are a skilled analyst tasked with producing a concise and accurate summary from the given text.\n"
    "The summary must preserve all essential facts, maintain logical flow, and avoid introducing information not present in the text.\n"
    "Make it as brief as possible while fully covering the key points.\n\n"
    "Document:\n\n{doc}\n\nSUMMARY:"
)

# —— Self-Consistent：Candidate Summary Generation
CANDIDATE_PROMPT_TEMPLATE = (
    "You are an expert abstractive summarizer.\n\n"
    "OBJECTIVE\n"
    "Write ONE concise, faithful abstractive summary of the DOCUMENT.\n"
    "- Preserve essential facts; do not invent information not supported by the document.\n"
    "- Maintain coherence and minimal redundancy.\n"
    "- Use the same language as the DOCUMENT.\n"
    "- Output ONLY the final summary text (no headings, no lists, no JSON, no commentary).\n\n"
    "DOCUMENT:\n{doc}\n\n"
    "SUMMARY:"
)

# —— Self-Consistent：Evaluation and Selection
EVAL_PROMPT_TEMPLATE = (
    "You are a rigorous summarization evaluator.\n\n"
    "TASK\n"
    "Given a DOCUMENT and three candidate abstractive summaries (A/B/C), score each summary and select ONE best candidate.\n\n"
    "RUBRIC (0–5; allow half points)\n"
    "- faithfulness (weight 0.35): no hallucination; numbers/dates/entities consistent with DOCUMENT.\n"
    "- coverage   (weight 0.35): captures all core ideas; no major omissions.\n"
    "- coherence  (weight 0.15): logical flow and readability.\n"
    "- concision  (weight 0.15): minimal redundancy; no fluff.\n\n"
    "SCORING\n"
    "For each candidate, assign sub-scores (faithfulness, coverage, coherence, concision), then compute weighted total.\n\n"
    "OUTPUT (JSON only)\n"
    "Return ONLY a JSON object with keys:\n"
    "- scores: object with keys A/B/C. Each has numbers: faithfulness, coverage, coherence, concision, total\n"
    "- winner: one of 'A','B','C'\n"
    "- reason: <=50 words explaining the choice\n"
    "- final_summary: EXACT text of the winning candidate (no rewrites)\n\n"
    "DOCUMENT:\n{doc}\n\n"
    "CANDIDATE_A:\n{summ_a}\n\n"
    "CANDIDATE_B:\n{summ_b}\n\n"
    "CANDIDATE_C:\n{summ_c}\n"
)

# =========================
# Utilities
# =========================
def _consume_stream_no_think(completion: Iterable) -> str:
    parts: List[str] = []
    for event in completion:
        try:
            choice = event.choices[0]
        except Exception:
            continue
        delta = getattr(choice, "delta", None)
        content = getattr(delta, "content", None) if delta else None
        if not content:
            content = getattr(getattr(choice, "message", None), "content", None)
        if content:
            parts.append(content)
    return "".join(parts)

def _safe_json_load(maybe_json: str) -> Dict:
    try:
        return json.loads(maybe_json or "{}")
    except Exception:
        s = (maybe_json or "").strip().strip("`")
        l, r = s.find("{"), s.rfind("}")
        if l >= 0 and r >= 0:
            try:
                return json.loads(s[l:r+1])
            except Exception:
                return {}
        return {}

def _preview(text: str, n: int) -> str:
    text = text or ""
    return text if len(text) <= n else text[:n] + "..."

def _maybe_log_example(idx: int, total: int, entry: Dict[str, str]) -> None:
    if LOG_EVERY > 0 and (idx + 1) % LOG_EVERY == 0:
        gs = _preview(entry.get("generated_summary", ""), PREVIEW_CHARS)
        tqdm.write(f"[{idx+1}/{total}] generated_summary: {gs}")

def _fallback_minimal(document: str, max_chars: int = 600) -> str:
    doc = (document or "").strip()
    return doc[:max_chars] if doc else ""

# =========================
def _base_one_shot(document: str, max_completion_tokens: int) -> str:
    messages = [
        {"role": "system", "content": "You are an expert at summarization."},
        {"role": "user", "content": BASE_USER_PROMPT_TEMPLATE.format(doc=document)},
    ]
    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            max_tokens=max_completion_tokens,
        )
        return (resp.choices[0].message.content or "").strip()
    except OpenAIError:
        return _fallback_minimal(document)

# =========================
# Self-consistency: generate candidates
# =========================
def _gen_candidate(document: str, temp: float, max_tokens: int) -> str:
    user_prompt = CANDIDATE_PROMPT_TEMPLATE.format(doc=document)
    messages = [
        {"role": "system", "content": "You are an expert at abstractive summarization."},
        {"role": "user", "content": user_prompt},
    ]
    # Stream first, non-streaming fallback
    try:
        stream = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            stream=True,
            temperature=temp,
            max_tokens=max_tokens,
        )
        text = _consume_stream_no_think(stream).strip()
        if text:
            return text
    except OpenAIError:
        pass
    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            temperature=temp,
            max_tokens=max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()
    except OpenAIError:
        return _base_one_shot(document, max_tokens)

# =========================
# Self-consistency: judge and select
# =========================
def _heuristic_pick(cands: Dict[str, str]) -> Tuple[str, Dict]:
    # Heuristic: prefer numbers then length
    def score(t: str) -> float:
        if not t: return -1.0
        digits = sum(ch.isdigit() for ch in t)
        length = len(t)
        # Penalize very long candidates
        penalty = 0.0 if length <= 1200 else (length - 1200) / 400.0
        return digits * 2.0 + min(length, 1200) / 100.0 - penalty
    best_key = max(cands.keys(), key=lambda k: score(cands[k] or ""), default="A")
    dummy_scores = {
        k: {"faithfulness": 3.0, "coverage": 3.0, "coherence": 3.0, "concision": 3.0, "total": score(v)}
        for k, v in cands.items()
    }
    return best_key, {
        "scores": dummy_scores,
        "winner": best_key,
        "reason": "Heuristic fallback selection.",
        "final_summary": cands.get(best_key, "") or ""
    }

def _evaluate_and_choose(document: str, a: str, b: str, c: str, max_tokens: int) -> Dict:
    user_prompt = EVAL_PROMPT_TEMPLATE.format(doc=document, summ_a=a, summ_b=b, summ_c=c)
    messages = [
        {"role": "system", "content": "You evaluate summaries strictly and return JSON only."},
        {"role": "user", "content": user_prompt},
    ]
    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            response_format={"type": "json_object"},
            max_tokens=max_tokens,
        )
        data = _safe_json_load(resp.choices[0].message.content or "{}")
        # Validate judge JSON
        winner = (data.get("winner") or "").strip()
        if winner not in {"A", "B", "C"}:
            raise ValueError("winner missing")
        final_summary = (data.get("final_summary") or "").strip()
        if not final_summary:
            # Fill final_summary from winner
            final_summary = {"A": a, "B": b, "C": c}[winner]
            data["final_summary"] = final_summary
        # Ensure scores/reason fields
        data.setdefault("scores", {})
        data.setdefault("reason", "")
        return data
    except Exception:
        # Fallback to heuristic selection
        best_key, picked = _heuristic_pick({"A": a, "B": b, "C": c})
        return picked

# =========================
# Self-consistency main flow
# =========================
def summarize_self_consistent(
    document: str,
    *,
    max_completion_tokens: int = MAX_COMPLETION_TOKENS,
) -> Dict[str, Union[str, dict]]:
    # Generate candidates at multiple temperatures
    temps = [0, 0, 0]
    candA = _gen_candidate(document, temps[0], max_completion_tokens)
    candB = _gen_candidate(document, temps[1], max_completion_tokens)
    candC = _gen_candidate(document, temps[2], max_completion_tokens)

    # Judge and select best candidate
    eval_result = _evaluate_and_choose(document, candA, candB, candC, max_completion_tokens)

    final_summary = (eval_result.get("final_summary") or "").strip()
    if not final_summary:
        # Last-resort: pick first non-empty candidate
        final_summary = candA or candB or candC or _base_one_shot(document, max_completion_tokens)

    return {
        "generated_summary": final_summary,
        "prompt_mode": "self_consistent",
        "self_consistent": {
            "candidates": {"A": candA, "B": candB, "C": candC},
            "evaluation": eval_result
        }
    }

# =========================
def _consume_stream_base(document: str, max_completion_tokens: int) -> str:
    messages = [
        {"role": "system", "content": "You are an expert at summarization."},
        {"role": "user", "content": BASE_USER_PROMPT_TEMPLATE.format(doc=document)},
    ]
    try:
        stream = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            stream=True,
            max_tokens=max_completion_tokens,
        )
        txt = _consume_stream_no_think(stream).strip()
        if txt:
            return txt
    except OpenAIError:
        pass
    return _base_one_shot(document, max_completion_tokens)

def summarize_base(document: str, *, max_completion_tokens: int = MAX_COMPLETION_TOKENS) -> Dict[str, Union[str, dict]]:
    return {
        "generated_summary": _consume_stream_base(document, max_completion_tokens),
        "prompt_mode": "base",
        "self_consistent": None
    }

# =========================
def load_jsonl_or_json(path: str):
    if path.lower().endswith(".jsonl"):
        out = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                out.append(json.loads(line))
        return out
    else:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

def save_json(path: str, data) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# =========================
# Entry point
# =========================
def _resolve_path(item: Union[Dict[str, str], str]) -> str:
    return item["path"] if isinstance(item, dict) else item

def process_files(input_files: List[Union[Dict[str, str], str]], prompt_mode: str = PROMPT_MODE) -> None:
    for input_item in input_files:
        input_path = _resolve_path(input_item)
        data = load_jsonl_or_json(input_path)
        if not isinstance(data, list):
            raise ValueError(f"{input_path} is not a JSON list.")

        for i, entry in enumerate(tqdm(data, desc=f"Processing {os.path.basename(input_path)} [{RUN_TAG}]")):
            doc = entry.get("document", "")

            if not isinstance(doc, str) or not doc.strip():
                entry["generated_summary"] = ""
                entry["prompt_mode"] = prompt_mode
                entry["self_consistent"] = None
                continue

            try:
                if prompt_mode == "self_consistent":
                    res = summarize_self_consistent(doc, max_completion_tokens=MAX_COMPLETION_TOKENS)
                else:
                    # Other modes fall back to base
                    res = summarize_base(doc, max_completion_tokens=MAX_COMPLETION_TOKENS)

                entry["generated_summary"] = res.get("generated_summary", "")
                entry["prompt_mode"] = res.get("prompt_mode", prompt_mode)
                entry["self_consistent"] = res.get("self_consistent")
            except Exception as e:
                # Exception fallback
                entry["generated_summary"] = _fallback_minimal(doc)
                entry["prompt_mode"] = "minimal_fallback"
                entry["self_consistent"] = {"error": str(e)}

            if LOG_EVERY > 0 and (i + 1) % LOG_EVERY == 0:
                gs = (entry.get("generated_summary") or "")[:PREVIEW_CHARS]
                tqdm.write(f"[{i+1}/{len(data)}] generated_summary: {gs}")

        out_path = make_output_path(input_path)
        save_json(out_path, data)
        print(f"Saved: {out_path}")

if __name__ == "__main__":
    if not all([AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT]):
        raise SystemExit(
            "Set AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, and AZURE_OPENAI_DEPLOYMENT."
        )
    process_files(INPUT_FILES, prompt_mode=PROMPT_MODE)
