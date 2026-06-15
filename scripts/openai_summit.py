# -*- coding: utf-8 -*-
"""Iterative refine summarization (iterative_refine or base mode)."""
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
TEMPERATURE = 0
# PROMPT_MODE: 'iterative_refine' or 'base'
PROMPT_MODE = os.getenv("PROMPT_MODE", "iterative_refine").lower()
assert PROMPT_MODE in {"iterative_refine", "base"}
RUN_TAG = "IR" if PROMPT_MODE == "iterative_refine" else "BASE"

LOG_EVERY = int(os.getenv("LOG_EVERY", "40"))
PREVIEW_CHARS = int(os.getenv("PREVIEW_CHARS", "1000"))

# =========================
# Input and output
# =========================
INPUT_FILES: List[Union[Dict[str, str], str]] = [
    {"path": r"./data/cnndm_test_100.json"},
    {"path": r"./data/wikihow_test_100.json"},
    {"path": r"./data/booksum_test_100.json"},
    {"path": r"./data/scigen_test_100.json"},
    {"path": r"./data/arxiv_test_100.json"},
]
OUTPUT_DIR = r"./output/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def make_output_path(input_path: str) -> str:
    base = os.path.splitext(os.path.basename(input_path))[0]
    safe_deploy = (AZURE_OPENAI_DEPLOYMENT or 'model').replace(" ", "-").replace("/", "_").replace(":", "_")
    return os.path.join(OUTPUT_DIR, f"{base}_{safe_deploy}_{RUN_TAG}_pred.json")

# =========================
# API client
# =========================
client = AzureOpenAI(
    api_version=AZURE_OPENAI_API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
)

# =========================
# Prompt templates
# =========================

# Summarizer · system
SUMMARIZER_SYSTEM = (
    "You are a summarizer that follows the output pattern. "
    "You write or revise the summary strictly according to the given instructions. "
    "Make sure the summary is concise and accurate. "
    "Only use information that appears in the document. "
    "Write in the same language as the document. "
    "Output ONLY the final summary text (no headings, no lists, no JSON, no notes)."
)

# Summarizer · 
SUMMARIZER_DRAFT_USER = (
    "You will write an initial abstractive summary of the DOCUMENT.\n"
    "- Preserve essential facts; keep numbers/dates/entities faithful to the document.\n"
    "- Keep it as short as possible while covering the key ideas.\n"
    "- Output ONLY the summary text (single paragraph preferred; no bullets).\n\n"
    "DOCUMENT:\n{doc}\n\n"
    "SUMMARY:"
)

# Evaluator · system
EVALUATOR_SYSTEM = (
    "You are a summary evaluator that follows the output pattern. "
    "You give a score (1-5) for the summary and provide revise suggestions. "
    "Your suggestions can be only from:\n"
    "1) Add the information of []\n"
    "2) Remove the information of []\n"
    "3) Rephrase the information of []\n"
    "4) Shorten the summary\n"
    "5) Do nothing\n"
    "Only ask for information that appeared in the document. "
    "If the summary is too long, ask for a shorter summary. Keep it short and concise. "
    "If there is no further revision needed, you must add \"<STOP>\" at the end of your comment. "
    "Give precise and clear suggestions. Return ONLY JSON according to the schema."
)

# Evaluator · 
EVALUATOR_USER = (
    "Evaluate the CURRENT_SUMMARY against the DOCUMENT.\n\n"
    "SCORING\n"
    "- Provide an overall integer score from 1 to 5 (5 means perfect: concise, accurate, complete and coherent; 1 is very poor).\n"
    "- Your score must correspond to your suggestions.\n\n"
    "OUTPUT (JSON only). Use exactly this shape:\n"
    "{{\n"
    '  "score": <integer 1-5>,\n'
    '  "suggestions": [\n'
    '    {{ "type": "add" | "remove" | "rephrase" | "shorten" | "none",\n'
    '       "content": "What to add/remove/rephrase, or \'none\'. Keep it precise.",\n'
    '       "evidence": "Short quotes from DOCUMENT (<=20 words) that support the change; empty if type is \'shorten\' or \'none\'."\n'
    "    }}\n"
    "  ],\n"
    '  "comment": "One or two sentences explaining the most important suggestion. Append \'<STOP>\' if no further revision is needed.",\n'
    '  "stop": <boolean>  \n'
    "}}\n\n"
    "STOP CONDITION\n"
    "- If and only if the score is 5 and no further revision is needed, set stop=true and append '<STOP>' to comment.\n"
    "- Otherwise set stop=false (even if score is 5 but you still have suggestions).\n\n"
    "DOCUMENT:\n{doc}\n\n"
    "CURRENT_SUMMARY:\n{summary}\n"
)

# Summarizer · 
SUMMARIZER_REFINE_USER = (
    "Revise the CURRENT_SUMMARY according to the EVALUATION suggestions.\n\n"
    "Rules:\n"
    "- Apply actionable suggestions faithfully:\n"
    "  - add: include only information supported by DOCUMENT; keep numbers/dates/entities exact.\n"
    "  - remove: delete the requested content.\n"
    "  - rephrase: rewrite the indicated part for clarity/neutral tone without changing meaning.\n"
    "  - shorten: reduce redundancy while preserving essential facts.\n"
    "  - none: make no changes.\n"
    "- If any suggestion would introduce information not in DOCUMENT, ignore that part and keep the summary faithful.\n"
    "- Keep the summary concise and coherent.\n"
    "- Output ONLY the revised summary text (no notes, no JSON).\n\n"
    "DOCUMENT:\n{doc}\n\n"
    "CURRENT_SUMMARY:\n{summary}\n\n"
    "EVALUATION (JSON):\n{evaluation_json}\n\n"
    "REVISED SUMMARY:"
)

# Base fallback prompt
BASE_USER_PROMPT_TEMPLATE = (
    "You are a skilled analyst tasked with producing a concise and accurate summary from the given text.\n"
    "The summary must preserve all essential facts, maintain logical flow, and avoid introducing information not present in the text.\n"
    "Make it as brief as possible while fully covering the key points.\n\n"
    "Document:\n\n{doc}\n\nSUMMARY:"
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

def _fallback_minimal(document: str, max_chars: int = 600) -> str:
    doc = (document or "").strip()
    return doc[:max_chars] if doc else ""

# =========================
# Summarizer calls
# =========================
def _summarizer_draft(document: str, max_tokens: int) -> str:
    messages = [
        {"role": "system", "content": SUMMARIZER_SYSTEM},
        {"role": "user", "content": SUMMARIZER_DRAFT_USER.format(doc=document)},
    ]
    # Stream first, then non-streaming fallback
    try:
        stream = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            stream=True,
            max_tokens=max_tokens,
            temperature=TEMPERATURE,
        )
        txt = _consume_stream_no_think(stream).strip()
        if txt:
            return txt
    except OpenAIError:
        pass
    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            max_tokens=max_tokens,
            temperature=TEMPERATURE,
        )
        return (resp.choices[0].message.content or "").strip()
    except OpenAIError:
        return _fallback_minimal(document)

def _summarizer_refine(document: str, current_summary: str, evaluation_json: Dict, max_tokens: int) -> str:
    messages = [
        {"role": "system", "content": SUMMARIZER_SYSTEM},
        {"role": "user", "content": SUMMARIZER_REFINE_USER.format(
            doc=document,
            summary=current_summary,
            evaluation_json=json.dumps(evaluation_json, ensure_ascii=False, indent=2),
        )},
    ]
    try:
        stream = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            stream=True,
            max_tokens=max_tokens,
            temperature=TEMPERATURE,
        )
        txt = _consume_stream_no_think(stream).strip()
        if txt:
            return txt
    except OpenAIError:
        pass
    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            max_tokens=max_tokens,
            temperature=TEMPERATURE,
        )
        return (resp.choices[0].message.content or "").strip()
    except OpenAIError:
        return current_summary or _fallback_minimal(document)

# =========================
# Evaluator (score 1-5; stop when score==5)
# =========================
def _evaluator(document: str, current_summary: str, max_tokens: int) -> Dict:
    messages = [
        {"role": "system", "content": EVALUATOR_SYSTEM},
        {"role": "user", "content": EVALUATOR_USER.format(doc=document, summary=current_summary)},
    ]
    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            response_format={"type": "json_object"},
            max_tokens=max_tokens,
            temperature=TEMPERATURE,
        )
        data = _safe_json_load(resp.choices[0].message.content or "{}")
    except OpenAIError:
        data = {}

    # Normalize evaluator output
    if not isinstance(data, dict):
        data = {}
    score = data.get("score")
    try:
        score = int(score)
    except Exception:
        score = 3
    score = max(1, min(5, score))

    suggestions = data.get("suggestions")
    if not isinstance(suggestions, list) or len(suggestions) == 0:
        # Default shorten suggestion
        suggestions = [{"type": "shorten", "content": "", "evidence": ""}]

    comment = str(data.get("comment") or "")
    stop_flag = bool(data.get("stop")) or comment.strip().endswith("<STOP>")
    # Stop only when score==5 and stop flag set
    stop = bool(stop_flag and score == 5)

    return {"score": score, "suggestions": suggestions, "comment": comment, "stop": stop}

# =========================
# Iterative refine loop
# =========================
def summarize_iterative_refine(
    document: str,
    *,
    max_rounds: int = 4,
    max_completion_tokens: int = MAX_COMPLETION_TOKENS,
) -> Dict[str, Union[str, dict]]:
    history: List[Dict] = []

    # Round 0: initial draft
    current = _summarizer_draft(document, max_completion_tokens)
    history.append({"round": 0, "summary": current, "evaluator": None})

    for r in range(1, max_rounds + 1):
        eval_json = _evaluator(document, current, max_completion_tokens)
        history[-1]["evaluator"] = eval_json

        if eval_json.get("stop") and eval_json.get("score", 0) == 5:
            break

        # Generate revised summary
        revised = _summarizer_refine(document, current, eval_json, max_completion_tokens)

        if not revised or revised.strip() == current.strip():
            eval_force = {"score": min(5, max(1, eval_json.get("score", 3))),
                          "suggestions": [{"type": "shorten", "content": "", "evidence": ""}],
                          "comment": "Force shorten to improve concision.", "stop": False}
            revised = _summarizer_refine(document, current, eval_force, max_completion_tokens) or current

        current = revised
        history.append({"round": r, "summary": current, "evaluator": None})

    return {"generated_summary": current, "prompt_mode": "iterative_refine", "iter_history": history}

# =========================
# Base fallback
# =========================
def summarize_base(document: str, *, max_completion_tokens: int = MAX_COMPLETION_TOKENS) -> Dict[str, Union[str, dict]]:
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
            temperature=TEMPERATURE,
        )
        txt = _consume_stream_no_think(stream).strip()
        if txt:
            return {"generated_summary": txt, "prompt_mode": "base", "iter_history": None}
    except OpenAIError:
        pass
    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            max_tokens=max_completion_tokens,
            temperature=TEMPERATURE,
        )
        return {"generated_summary": (resp.choices[0].message.content or "").strip(), "prompt_mode": "base", "iter_history": None}
    except OpenAIError as e:
        return {"generated_summary": _fallback_minimal(document), "prompt_mode": "minimal_fallback", "iter_history": None, "error": str(e)}

# =========================
# I/O helpers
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
                entry["iter_history"] = None
                continue

            try:
                if prompt_mode == "iterative_refine":
                    res = summarize_iterative_refine(doc, max_rounds=4, max_completion_tokens=MAX_COMPLETION_TOKENS)
                else:
                    res = summarize_base(doc, max_completion_tokens=MAX_COMPLETION_TOKENS)

                entry["generated_summary"] = res.get("generated_summary", "")
                entry["prompt_mode"] = res.get("prompt_mode", prompt_mode)
                entry["iter_history"] = res.get("iter_history")
            except Exception as e:
                entry["generated_summary"] = _fallback_minimal(doc)
                entry["prompt_mode"] = "minimal_fallback"
                entry["iter_history"] = [{"round": -1, "error": str(e)}]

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
