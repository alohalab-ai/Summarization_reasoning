# -*- coding: utf-8 -*-
"""Decomposition: chunk, summarize blocks, then merge."""
# -*- coding: utf-8 -*-
import os
import json
import math
import re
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
LOG_EVERY = int(os.getenv("LOG_EVERY", "40"))
PREVIEW_CHARS = int(os.getenv("PREVIEW_CHARS", "800"))
TEMPERATURE=0
# PROMPT_MODE: 'two_stage_merge' or 'base'
PROMPT_MODE = os.getenv("PROMPT_MODE", "two_stage_merge").lower()
assert PROMPT_MODE in {"two_stage_merge", "base"}
RUN_TAG = "TSM" if PROMPT_MODE == "two_stage_merge" else "BASE"

# =========================
# Input and output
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

# =========================
# Azure OpenAI client
# =========================
client = AzureOpenAI(
    api_version=AZURE_OPENAI_API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
)

# =========================
# Utilities
# =========================
def _split_sentences(text: str) -> List[str]:
    raw = re.split(r'(?<=[\.!\?。？！])\s+|\n+', (text or "").strip())
    sents = [s.strip() for s in raw if len(s.strip()) >= 2]
    return sents

def _normalize_tokens(s: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9\u4e00-\u9fa5]+", (s or "").lower())

def _jaccard(a: str, b: str) -> float:
    A = set(_normalize_tokens(a)); B = set(_normalize_tokens(b))
    if not A or not B: return 0.0
    return len(A & B) / len(A | B)

def _preview(text: str, n: int = PREVIEW_CHARS) -> str:
    text = text or ""
    return text if len(text) <= n else text[:n] + "..."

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

# Heuristic fallback for stage-1 chunking
def _heuristic_chunk(document: str) -> Dict:
    sents = _split_sentences(document)
    n = len(sents)
    if n == 0:
        return {"doc_stats": {"total_sentences": 0, "chunks": 0}, "chunks": []}

    # Adaptive chunk count (~12 blocks)
    target = 12
    m = max(1, math.ceil(n / target))
    size = max(5, min(20, math.ceil(n / m)))
    chunks = []
    idx = 0
    cid = 1
    while idx < n:
        start = idx
        end = min(n - 1, idx + size - 1)
        # Sentence-boundary chunks
        piece = sents[start:end+1]
        # Placeholder block summary
        core = []
        if piece:
            core.append(piece[0])
        if len(piece) > 2:
            core.append(piece[len(piece)//2])
        if len(piece) > 1:
            core.append(piece[-1])
        summary = " ".join(core)[:600]

        # Placeholder context sentences
        pick = []
        lens = sorted(range(len(piece)), key=lambda i: len(piece[i]), reverse=True)
        for i in lens[:2]:
            pick.append(piece[i])
        if piece:
            pick.append(piece[0])
        if len(piece) > 1:
            pick.append(piece[-1])
        if len(piece) > 3:
            pick.append(piece[len(piece)//2])
        # Deduplicate and trim contexts
        seen = set()
        ctxs = []
        for t in pick:
            t = t.strip()
            if t and t not in seen:
                seen.add(t)
                ctxs.append(t[:220] + ("..." if len(t) > 220 else ""))  # truncate
        ctxs = ctxs[:6] if len(ctxs) > 6 else ctxs

        chunks.append({
            "id": cid,
            "span": {"start": start, "end": end},
            "summary": summary,
            "contexts": ctxs
        })
        cid += 1
        idx = end + 1

    return {"doc_stats": {"total_sentences": n, "chunks": len(chunks)}, "chunks": chunks}

# =========================
# Stage 1: chunk and summarize blocks
# =========================
STAGE1_SYSTEM = (
    "You are a planner and summarizer. "
    "Decompose the document into coherent contiguous chunks, then write a concise abstractive summary and a set of short supporting contexts for each chunk. "
    "Return ONLY a JSON object that matches the schema."
)

STAGE1_USER_TEMPLATE = (
    "TASK\n"
    "1) Split the DOCUMENT into sentences D[0..N-1] using '.', '?', '!', and Chinese '。？！' as boundaries. "
    "   Treat a standalone heading as a sentence only if it carries semantic content.\n"
    "2) Decompose the document into M contiguous chunks over D. Decide M adaptively by length and topic; a typical chunk has 5–20 sentences, but this is not strict. "
    "   Allow up to 1-sentence overlap with the next chunk if it improves coherence.\n"
    "3) For each chunk c_i = D[start..end]:\n"
    "   - Write an abstractive summary s_i (paraphrased, concise, same language as DOCUMENT; no lists).\n"
    "   - Provide 3–6 short contexts (1–2 clauses each, ≤220 chars) that capture the key facts needed later to maintain coherence and faithfulness. "
    "     Contexts may be lightly adjusted paraphrases; keep them factual and grounded in the chunk.\n\n"
    "GUIDELINES\n"
    "- Faithfulness: do not invent information; keep numbers/dates/entities accurate.\n"
    "- Coverage: across chunks, capture the document’s major ideas with minimal redundancy.\n"
    "- Order: keep chunks in reading order by span start.\n\n"
    "RETURN (JSON only; match the schema exactly):\n"
    "{{\n"
    '  "doc_stats": {{"total_sentences": N, "chunks": M}},\n'
    '  "chunks": [\n'
    "    {{\n"
    '      "id": <int 1-based>,\n'
    '      "span": {{"start": <int 0-based>, "end": <int inclusive>}},\n'
    '      "summary": "<abstractive summary for D[start..end]>",\n'
    '      "contexts": ["<short context>", "..."]\n'
    "    }}\n"
    "  ]\n"
    "}}\n\n"
    "CONSTRAINTS\n"
    "- Output ONLY the JSON object; no extra text.\n"
    "- Keep chunks strictly ascending by span.start; avoid overlaps >1 sentence; ensure 0 ≤ start ≤ end < N.\n\n"
    "DOCUMENT:\n{doc}\n"
)

STAGE1_SCHEMA = {
    "name": "chunk_plan_schema",
    "schema": {
        "type": "object",
        "properties": {
            "doc_stats": {
                "type": "object",
                "properties": {
                    "total_sentences": {"type": "integer"},
                    "chunks": {"type": "integer"}
                },
                "required": ["total_sentences", "chunks"]
            },
            "chunks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "span": {
                            "type": "object",
                            "properties": {"start": {"type": "integer"}, "end": {"type": "integer"}},
                            "required": ["start", "end"]
                        },
                        "summary": {"type": "string"},
                        "contexts": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["id", "span", "summary", "contexts"]
                }
            }
        },
        "required": ["doc_stats", "chunks"]
    }
}

def run_stage1(document: str, *, max_completion_tokens: int = MAX_COMPLETION_TOKENS) -> Dict:
    messages = [
        {"role": "system", "content": STAGE1_SYSTEM},
        {"role": "user", "content": STAGE1_USER_TEMPLATE.format(doc=document)},
    ]
    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            response_format={"type": "json_schema", "json_schema": STAGE1_SCHEMA},
            max_tokens=max_completion_tokens,
            temperature=TEMPERATURE,
        )
        data = _safe_json_load(resp.choices[0].message.content or "{}")
    except OpenAIError:
        data = {}

    # Validate stage-1 JSON
    if not isinstance(data, dict) or "chunks" not in data or not isinstance(data["chunks"], list) or not data["chunks"]:
        return _heuristic_chunk(document)

    # Clean chunk fields
    chunks = []
    total_sents = int(data.get("doc_stats", {}).get("total_sentences") or 0)
    for itm in data["chunks"]:
        if not isinstance(itm, dict):
            continue
        try:
            cid = int(itm.get("id"))
            span = itm.get("span") or {}
            st = int(span.get("start"))
            ed = int(span.get("end"))
            summ = (itm.get("summary") or "").strip()
            ctxs = [str(x).strip()[:220] for x in (itm.get("contexts") or []) if str(x).strip()]
            if cid <= 0 or st < 0 or ed < st or not summ:
                continue
            chunks.append({"id": cid, "span": {"start": st, "end": ed}, "summary": summ, "contexts": ctxs[:6]})
        except Exception:
            continue

    if not chunks:
        return _heuristic_chunk(document)

    # Sort chunks by id
    chunks = sorted(chunks, key=lambda x: (x["span"]["start"], x["id"]))
    return {"doc_stats": {"total_sentences": total_sents or len(_split_sentences(document)), "chunks": len(chunks)}, "chunks": chunks}

# =========================
# Stage 2: merge block summaries
# =========================
STAGE2_SYSTEM_SUPPORT = (
    "You are a merger that produces a single high-quality abstractive summary. "
    "Use the chunk summaries as the primary gist. Use the contexts only to verify and improve factual accuracy and coherence. "
    "Output ONLY the final summary text (no lists, no JSON, no mention of 'document', 'context', or 'summary')."
)

STAGE2_USER_SUPPORT = (
    "Below are summaries of different parts:\n---\n{chunk_summaries_json}\n---\n"
    "Below are the supporting contexts for the summaries:\n---\n{chunk_contexts_json}\n---\n"
    "Merge the given summaries into one single concise summary that covers all key information. "
    "Use the contexts to proofread, resolve conflicts, keep terminology consistent, and maintain a clear overall chronology and outcome.\n\n"
    "FINAL SUMMARY:"
)

def run_stage2_merge(chunks: List[Dict], *, max_completion_tokens: int = MAX_COMPLETION_TOKENS) -> str:
    # Pass compact JSON to merge stage
    summaries = [{"id": c["id"], "summary": c["summary"]} for c in chunks]
    contexts = [{"id": c["id"], "contexts": c.get("contexts", [])[:6]} for c in chunks]
    user_prompt = STAGE2_USER_SUPPORT.format(
        chunk_summaries_json=json.dumps(summaries, ensure_ascii=False, indent=2),
        chunk_contexts_json=json.dumps(contexts, ensure_ascii=False, indent=2),
    )
    messages = [
        {"role": "system", "content": STAGE2_SYSTEM_SUPPORT},
        {"role": "user", "content": user_prompt},
    ]
    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            max_tokens=max_completion_tokens,
            temperature=TEMPERATURE,
        )
        return (resp.choices[0].message.content or "").strip()
    except OpenAIError:
        # Concatenate block summaries as fallback
        stitched = " ".join([c["summary"] for c in chunks])
        return stitched[:2000]

# =========================
BASE_USER_PROMPT_TEMPLATE = (
    "You are a skilled analyst tasked with producing a concise and accurate summary from the given text.\n"
    "The summary must preserve essential facts, maintain logical flow, and avoid introducing information not present in the text.\n"
    "Make it as brief as possible while fully covering the key points.\n\n"
    "Document:\n\n{doc}\n\nSUMMARY:"
)
def summarize_base(document: str, *, max_completion_tokens: int = MAX_COMPLETION_TOKENS) -> Dict[str, Union[str, dict]]:
    messages = [
        {"role": "system", "content": "You are an expert at summarization."},
        {"role": "user", "content": BASE_USER_PROMPT_TEMPLATE.format(doc=document)},
    ]
    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            max_tokens=max_completion_tokens,
            temperature=TEMPERATURE,
        )
        return {"generated_summary": (resp.choices[0].message.content or "").strip(), "prompt_mode": "base", "two_stage": None}
    except OpenAIError as e:
        # Simple fallback
        sents = _split_sentences(document)
        return {"generated_summary": " ".join(sents[:3])[:1200] or document[:800], "prompt_mode": "minimal_fallback", "two_stage": {"error": str(e)}}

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
# Main pipeline
# =========================
def two_stage_merge(document: str, *, max_completion_tokens: int = MAX_COMPLETION_TOKENS) -> Dict[str, Union[str, dict]]:
    # Stage 1 with fallback
    stage1 = run_stage1(document, max_completion_tokens=max_completion_tokens)

    # Stage 2 with fallback
    final_summary = run_stage2_merge(stage1.get("chunks", []), max_completion_tokens=max_completion_tokens)
    if not final_summary.strip():
        # Second fallback: compress concatenated blocks
        stitched = " ".join([c["summary"] for c in stage1.get("chunks", [])])
        return {"generated_summary": summarize_base(stitched, max_completion_tokens=max_completion_tokens)["generated_summary"],
                "prompt_mode": "two_stage_merge", "two_stage": stage1}

    return {"generated_summary": final_summary.strip(), "prompt_mode": "two_stage_merge", "two_stage": stage1}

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
                entry["two_stage"] = None
                continue

            try:
                if prompt_mode == "two_stage_merge":
                    res = two_stage_merge(doc, max_completion_tokens=MAX_COMPLETION_TOKENS)
                else:
                    res = summarize_base(doc, max_completion_tokens=MAX_COMPLETION_TOKENS)

                entry["generated_summary"] = res.get("generated_summary", "")
                entry["prompt_mode"] = res.get("prompt_mode", prompt_mode)
                entry["two_stage"] = res.get("two_stage")
            except Exception as e:
                sents = _split_sentences(doc)
                entry["generated_summary"] = " ".join(sents[:3])[:1200] or doc[:800]
                entry["prompt_mode"] = "minimal_fallback"
                entry["two_stage"] = {"error": str(e)}

            if LOG_EVERY > 0 and (i + 1) % LOG_EVERY == 0:
                tqdm.write(f"[{i+1}/{len(data)}] preview: {_preview(entry.get('generated_summary',''))}")

        out_path = make_output_path(input_path)
        save_json(out_path, data)
        print(f"Saved: {out_path}")

# =========================
# Entry point
# =========================
if __name__ == "__main__":
    if not all([AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT]):
        raise SystemExit(
            "Set AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, and AZURE_OPENAI_DEPLOYMENT."
        )
    process_files(INPUT_FILES, prompt_mode=PROMPT_MODE)
