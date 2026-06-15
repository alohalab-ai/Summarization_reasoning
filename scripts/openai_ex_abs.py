# -*- coding: utf-8 -*-
"""Extract-to-abstract two-stage summarization."""
# -*- coding: utf-8 -*-
import os
import json
import time
import re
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
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))

# PROMPT_MODE: 'base' or 'extractive_abstractive'
PROMPT_MODE = os.getenv("PROMPT_MODE", "extractive_abstractive").lower()
assert PROMPT_MODE in {"base", "extractive_abstractive"}, "PROMPT_MODE must be 'base' or 'extractive_abstractive'"
RUN_TAG = "EA" if PROMPT_MODE == "extractive_abstractive" else "BASE"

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

# Base (single-stage)
BASE_USER_PROMPT_TEMPLATE = (
    "You are a skilled analyst tasked with producing a concise and accurate summary from the given text.\n"
    "The summary must preserve all essential facts, maintain logical flow, and avoid introducing information not present in the text.\n"
    "Make it as brief as possible while fully covering the key points.\n\n"
    "Document:\n\n{doc}\n\nSUMMARY:"
)

# ========== Phrase1：Extract（JSON-only）==========
EXTRACT_PROMPT_TEMPLATE = (
    "You are an extractive selector. Your job is to pick the most salient sentences from a document.\n\n"
    "TASKS\n"
    "1) Split the document into sentences. Use '.', '?', '!', and Chinese '。？！' as boundaries. "
    "   Treat a standalone heading line as a sentence only if it carries semantic content.\n"
    "2) Let N = total number of sentences.\n"
    "3) Decide the selection budget K by this policy (then clamp to N):\n"
    "   - if N ≤ 6: K = min(N, 3)\n"
    "   - if 7 ≤ N ≤ 12: K = 4\n"
    "   - if 13 ≤ N ≤ 24: K = 6\n"
    "   - if 25 ≤ N ≤ 60: K = 10\n"
    "   - if N > 60: K = 14\n"
    "4) Select K sentences that maximize salience and minimize redundancy.\n"
    "   Aim for coverage (e.g., who/what/when/why/impact; or problem/method/results/limitations) and spread across the document.\n"
    "5) Keep each selected sentence EXACTLY as it appears in the document (no edits, no merges, no paraphrase).\n"
    "6) Preserve the original reading order: indices strictly ascending.\n\n"
    "RETURN\n"
    "Return ONLY a valid JSON object with exactly these keys:\n"
    "{{\n"
    '  "stats": {{ "total_sentences": N, "selected_budget": K }},\n'
    '  "selected": [\n'
    '    {{ "index": <0-based integer>, "text": "<verbatim sentence>" }},\n'
    "    ...\n"
    "  ]\n"
    "}}\n\n"
    "CONSTRAINTS\n"
    "- Do not output anything outside the JSON object.\n"
    '- \"text\" must be a verbatim substring from the document.\n'
    "- No extra keys (e.g., no reasons, scores, domains).\n"
    "- Exclude boilerplate (nav, ads, figure captions) unless they carry essential facts.\n\n"
    "DOCUMENT:\n{doc}\n"
)

# ========== Phrase2：Abstractive（EVIDENCE + DOCUMENT）==========
ABSTRACT_PROMPT_TEMPLATE = (
    "You are an abstractive summarizer.\n\n"
    "INPUTS\n"
    "- EVIDENCE: JSON from the previous extractive stage (fields: stats, selected). "
    "If EVIDENCE.selected is empty, ignore EVIDENCE and rely solely on DOCUMENT.\n"
    "- DOCUMENT: the full original text, to resolve pronouns and context. Do not add content not supported by the document.\n\n"
    "GOAL\n"
    "Write a concise, faithful abstractive summary that:\n"
    "- preserves essential facts supported by EVIDENCE when available (and consistent with DOCUMENT),\n"
    "- maintains logical flow and coherence,\n"
    "- avoids copying sentences verbatim (short quotes ≤ 10 words only if necessary),\n"
    "- uses the minimum length that still covers the key ideas (no fixed sentence count).\n\n"
    "OUTPUT\n"
    "Output ONLY the final summary text (no headings, no lists, no JSON, no commentary).\n\n"
    "EVIDENCE:\n{extract_json}\n\n"
    "DOCUMENT:\n{doc}\n\n"
    "SUMMARY:"
)

# =========================
# Utilities
# =========================
def _consume_stream_no_think(completion: Iterable) -> str:
    visible_parts: List[str] = []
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
            visible_parts.append(content)
    return "".join(visible_parts)

def _split_sentences(text: str) -> List[str]:
    # Sentence splitting on punctuation and newlines
    raw = re.split(r'(?<=[\.!\?。？！])\s+|\n+', (text or "").strip())
    sents = [s.strip() for s in raw if len(s.strip()) >= 2]
    return sents

def _compute_budget(n: int) -> int:
    if n <= 6: return min(n, 3)
    if n <= 12: return 4
    if n <= 24: return 6
    if n <= 60: return 10
    return 14

def _naive_extract(document: str) -> Dict:
    sents = _split_sentences(document)
    n = len(sents)
    k = _compute_budget(n)
    idxs = set()
    if n > 0: idxs.add(0)
    if n > 1: idxs.add(n - 1)
    # Pick mid-length sentences
    middle_sorted = sorted(range(n), key=lambda i: (-len(sents[i]), abs(i - n / 2)))
    for i in middle_sorted:
        if len(idxs) >= k: break
        idxs.add(i)
    sel = [{"index": i, "text": sents[i]} for i in sorted(list(idxs))]
    return {"stats": {"total_sentences": n, "selected_budget": k}, "selected": sel[:k]}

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

def _truncate_json_for_prompt(d: Dict, max_chars: int = 4000) -> str:
    s = json.dumps(d, ensure_ascii=False, separators=(",", ":"))
    if len(s) <= max_chars:
        return s
    stats = d.get("stats", {})
    sel = d.get("selected", []) or []
    keep = []
    for item in sel:
        one = {"index": item.get("index"), "text": str(item.get("text", ""))}
        # Truncate long sentence text
        if len(one["text"]) > 220:
            one["text"] = one["text"][:200] + "..."
        keep.append(one)
        s2 = json.dumps({"stats": stats, "selected": keep}, ensure_ascii=False, separators=(",", ":"))
        if len(s2) > max_chars:
            keep = keep[:-1]
            break
    return json.dumps({"stats": stats, "selected": keep}, ensure_ascii=False, separators=(",", ":"))

# =========================
# Stage 1: extract salient sentences
# =========================
def run_extract(document: str) -> Dict:
    user_prompt = EXTRACT_PROMPT_TEMPLATE.format(doc=document)
    messages = [
        {"role": "system", "content": "You select salient sentences accurately and return strict JSON only."},
        {"role": "user", "content": user_prompt},
    ]
    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            response_format={"type": "json_object"},
            max_tokens=2048,
            temperature=TEMPERATURE,
        )
        data = _safe_json_load(resp.choices[0].message.content or "{}")
    except Exception:
        data = {}

    if not isinstance(data, dict):
        data = {}
    stats = data.get("stats") or {}
    selected = data.get("selected") or []

    # Clean selected sentences
    cleaned = []
    if isinstance(selected, list) and selected:
        for item in selected:
            if not isinstance(item, dict):
                continue
            try:
                idx = int(item.get("index"))
                txt = str(item.get("text", "")).strip()
            except Exception:
                continue
            if txt:
                cleaned.append({"index": idx, "text": txt})
        cleaned = sorted(cleaned, key=lambda x: x["index"])

    if not cleaned:
        return _naive_extract(document)

    total = int(stats.get("total_sentences") or 0)
    budget = int(stats.get("selected_budget") or len(cleaned))
    return {"stats": {"total_sentences": total, "selected_budget": budget}, "selected": cleaned}

# =========================
# Stage 2: abstractive summary with fallbacks
# =========================
def build_abstractive_messages(document: str, extract_json: Dict) -> List[Dict[str, str]]:
    ev = extract_json if isinstance(extract_json, dict) else {"stats": {"total_sentences": 0, "selected_budget": 0}, "selected": []}
    ev_str = _truncate_json_for_prompt(ev, max_chars=4000)
    user_prompt = ABSTRACT_PROMPT_TEMPLATE.format(extract_json=ev_str, doc=document)
    return [
        {"role": "system", "content": "You are an expert at abstractive summarization."},
        {"role": "user", "content": user_prompt},
    ]

def _base_one_shot(document: str, max_completion_tokens: int) -> str:
    messages = [
        {"role": "system", "content": "You are an expert at summarization."},
        {"role": "user", "content": BASE_USER_PROMPT_TEMPLATE.format(doc=document)},
    ]
    resp = client.chat.completions.create(
        model=AZURE_OPENAI_DEPLOYMENT,
        messages=messages,
        max_tokens=max_completion_tokens,
        temperature=TEMPERATURE,
    )
    return (resp.choices[0].message.content or "").strip()

def _fallback_minimal(document: str, max_sents: int = 3) -> str:
    sents = _split_sentences(document)
    if not sents:
        return (document or "")[:500]
    return " ".join(sents[:max_sents]).strip()[:1000]

def summarize_extractive_abstractive(
    document: str,
    *,
    max_completion_tokens: int = MAX_COMPLETION_TOKENS,
) -> Dict[str, Union[str, dict]]:
    # Extract stage
    extract_json = run_extract(document)

    # Abstractive stage
    messages = build_abstractive_messages(document, extract_json)

    # Try streaming
    try:
        stream = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            stream=True,
            max_tokens=max_completion_tokens,
           temperature=TEMPERATURE,
        )
        summary = _consume_stream_no_think(stream).strip()
        if summary:
            return {"generated_summary": summary, "prompt_mode": "extractive_abstractive", "extract": extract_json}
    except OpenAIError:
        pass

    # Non-streaming retry
    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            max_tokens=max_completion_tokens,
            temperature=TEMPERATURE,
        )
        summary = (resp.choices[0].message.content or "").strip()
        if summary:
            return {"generated_summary": summary, "prompt_mode": "extractive_abstractive", "extract": extract_json}
    except OpenAIError:
        pass

    # Fallback to base single-stage
    try:
        summary = _base_one_shot(document, max_completion_tokens)
        if summary:
            return {"generated_summary": summary, "prompt_mode": "base_fallback", "extract": extract_json}
    except OpenAIError:
        pass

    # Minimal fallback summary
    summary = _fallback_minimal(document)
    return {"generated_summary": summary, "prompt_mode": "minimal_fallback", "extract": extract_json}

# =========================
def build_base_messages(document: str) -> List[Dict[str, str]]:
    user_prompt = BASE_USER_PROMPT_TEMPLATE.format(doc=document)
    return [
        {"role": "system", "content": "You are an expert at summarization."},
        {"role": "user", "content": user_prompt},
    ]

def summarize_base(
    document: str,
    *,
    max_completion_tokens: int = MAX_COMPLETION_TOKENS,
) -> Dict[str, Union[str, dict]]:
    messages = build_base_messages(document)
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            stream = client.chat.completions.create(
                model=AZURE_OPENAI_DEPLOYMENT,
                messages=messages,
                stream=True,
                max_tokens=max_completion_tokens,
                temperature=TEMPERATURE,
            )
            summary = _consume_stream_no_think(stream)
            return {"generated_summary": summary.strip(), "prompt_mode": "base", "extract": None}
        except OpenAIError as e:
            last_err = e
            time.sleep(1.5 ** attempt)

    # Non-streaming fallback
    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            max_tokens=max_completion_tokens,
            temperature=TEMPERATURE,
        )
        return {"generated_summary": (resp.choices[0].message.content or "").strip(), "prompt_mode": "base", "extract": None}
    except OpenAIError as e:
        # Final fallback
        return {"generated_summary": _fallback_minimal(document), "prompt_mode": "minimal_fallback", "extract": None, "error": str(e)}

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

def _preview(text: str, n: int) -> str:
    text = text or ""
    return text if len(text) <= n else text[:n] + "..."

def _maybe_log_example(idx: int, total: int, entry: Dict[str, str]) -> None:
    if LOG_EVERY > 0 and (idx + 1) % LOG_EVERY == 0:
        gs = _preview(entry.get("generated_summary", ""), PREVIEW_CHARS)
        tqdm.write(f"[{idx+1}/{total}] generated_summary: {gs}")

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
                entry["extract"] = None
                _maybe_log_example(i, len(data), entry)
                continue

            try:
                if prompt_mode == "extractive_abstractive":
                    res = summarize_extractive_abstractive(
                        doc,
                        max_completion_tokens=MAX_COMPLETION_TOKENS,
                    )
                else:
                    res = summarize_base(
                        doc,
                        max_completion_tokens=MAX_COMPLETION_TOKENS,
                    )
                entry["generated_summary"] = res.get("generated_summary", "")
                entry["prompt_mode"] = res.get("prompt_mode", prompt_mode)
                entry["extract"] = res.get("extract")
            except Exception as e:
                # Never leave summary empty on error
                entry["generated_summary"] = _fallback_minimal(doc)
                entry["prompt_mode"] = "minimal_fallback"
                entry["extract"] = None
                entry["error"] = str(e)

            _maybe_log_example(i, len(data), entry)

        out_path = make_output_path(input_path)
        save_json(out_path, data)
        print(f"Saved: {out_path}")

if __name__ == "__main__":
    if not all([AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT]):
        raise SystemExit(
            "Set AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, and AZURE_OPENAI_DEPLOYMENT."
        )
    process_files(INPUT_FILES, prompt_mode=PROMPT_MODE)
