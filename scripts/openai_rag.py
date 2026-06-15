# -*- coding: utf-8 -*-
"""Citation-grounded summarization (summary with citations)."""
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

MAX_COMPLETION_TOKENS = int(os.getenv("MAX_COMPLETION_TOKENS", "2000"))
LOG_EVERY = int(os.getenv("LOG_EVERY", "40"))
PREVIEW_CHARS = int(os.getenv("PREVIEW_CHARS", "800"))
TEMPERATURE=0
# PROMPT_MODE: 'summary_with_citations' or 'base'
PROMPT_MODE = os.getenv("PROMPT_MODE", "summary_with_citations").lower()
assert PROMPT_MODE in {"summary_with_citations", "base"}
RUN_TAG = "SWC" if PROMPT_MODE == "summary_with_citations" else "BASE"

# =========================
# Input and output
# =========================
INPUT_FILES: List[Union[Dict[str, str], str]] = [
    # {"path": r"./data/cnndm_test_100.json"},
    # {"path": r"./data/reddit_test_100.json"},
    # {"path": r"./data/samsum_test_100.json"},
    # {"path": r"./data/multinews_test_100.json"},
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
# Prompt: joint summary + alignment JSON
# =========================
SYSTEM_PROMPT = (
    "You are a faithful abstractive summarizer and evidence aligner. "
    "Do all necessary reasoning internally. Output ONLY a JSON object that matches the schema. "
    "Do not include any notes, headings, lists, or commentary outside the JSON."
)

USER_PROMPT_TEMPLATE = (
    "TASK\n"
    "Write an abstractive summary for the DOCUMENT and, for each summary sentence, "
    "cite up to 3 supporting sentences from the provided SENTENCES array and explain briefly why it is important.\n\n"
    "GUIDELINES\n"
    "- Faithfulness: Do not invent content not supported by DOCUMENT.\n"
    "- Paraphrase: Do not copy support sentences verbatim into the summary (short quotes ≤ 10 words only if necessary).\n"
    "- Concision: Use the minimum length that still covers the key ideas (no fixed number of sentences).\n"
    "- Citations: Every summary sentence should have 1–3 supports, each a verbatim item from SENTENCES by index.\n"
    "- Language: Write in the same language as DOCUMENT.\n"
    "- Order: Keep the summary’s sentence order coherent; supports can come from anywhere in the document.\n\n"
    "RETURN (JSON only; match the schema exactly)\n"
    "Fields:\n"
    "- summary_text: string (the final abstractive summary as one block of text)\n"
    "- summary_sentences: array of objects {{id: 1-based integer, text: string}}\n"
    "- alignments: array of objects {{\n"
    "    summary_id: integer (must match an id in summary_sentences),\n"
    "    support: array of up to 3 objects {{index: 0-based integer, text: verbatim from SENTENCES[index] (≤220 chars; append '...' if truncated)}},\n"
    "    importance_reason: string (≤25 words),\n"
    "    support_strength: integer in [1,5]\n"
    "  }}\n\n"
    "CONSTRAINTS\n"
    "- Output ONLY the JSON object (no extra text).\n"
    "- All evidence under support.text must be verbatim from SENTENCES.\n"
    "- If a summary sentence is purely connective, allow support=[] and set importance_reason='connective'.\n\n"
    "SENTENCES (0-based array):\n{sentences_json}\n\n"
    "DOCUMENT (full text, for context disambiguation):\n{doc}\n"
)

# JSON schema for model output
SUMMARY_WITH_CITATIONS_SCHEMA = {
    "name": "summary_with_citations_schema",
    "schema": {
        "type": "object",
        "properties": {
            "summary_text": {"type": "string"},
            "summary_sentences": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "text": {"type": "string"}
                    },
                    "required": ["id", "text"]
                }
            },
            "alignments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "summary_id": {"type": "integer"},
                        "support": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "index": {"type": "integer"},
                                    "text": {"type": "string"}
                                },
                                "required": ["index", "text"]
                            }
                        },
                        "importance_reason": {"type": "string"},
                        "support_strength": {"type": "integer", "minimum": 1, "maximum": 5}
                    },
                    "required": ["summary_id", "support", "importance_reason", "support_strength"]
                }
            }
        },
        "required": ["summary_text", "summary_sentences", "alignments"]
    }
}

# =========================
def _split_sentences(text: str) -> List[str]:
    raw = re.split(r'(?<=[\.!\?。？！])\s+|\n+', (text or "").strip())
    sents = [s.strip() for s in raw if len(s.strip()) >= 2]
    return sents

def _normalize_tokens(s: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9\u4e00-\u9fa5]+", (s or "").lower())

def _jaccard(a: str, b: str) -> float:
    A = set(_normalize_tokens(a))
    B = set(_normalize_tokens(b))
    if not A or not B: return 0.0
    return len(A & B) / len(A | B)

def _truncate(s: str, limit: int = 220) -> str:
    s = s or ""
    return s if len(s) <= limit else s[:limit] + "..."

def _pack_sentences_for_prompt(sents: List[str], max_chars: int = 18000, max_items: int = 400) -> List[str]:
    """Limit SENTENCES count/length passed to the model."""
    out = []
    total = 0
    for i, sen in enumerate(sents[:max_items]):
        js = json.dumps(sen, ensure_ascii=False)
        if total + len(js) + 1 > max_chars:
            break
        out.append(sen)
        total += len(js) + 1
    return out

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

def _heuristic_align(summary_text: str, doc_sents: List[str], topk: int = 3) -> Dict:
    """Build a simple explanatory output when model JSON is missing or invalid."""
    summ_sents = _split_sentences(summary_text)
    summary_items = [{"id": i + 1, "text": s} for i, s in enumerate(summ_sents)]
    alignments = []
    for i, s in enumerate(summ_sents, 1):
        scored = [(idx, _jaccard(s, t)) for idx, t in enumerate(doc_sents)]
        scored.sort(key=lambda x: x[1], reverse=True)
        supports = []
        for idx, sc in scored[:topk]:
            if sc <= 0.0:  # no similar support found
                continue
            supports.append({"index": int(idx), "text": _truncate(doc_sents[idx])})
        alignments.append({
            "summary_id": i,
            "support": supports,
            "importance_reason": "key point of the document" if supports else "connective",
            "support_strength": 3 if supports else 1
        })
    return {
        "summary_text": summary_text,
        "summary_sentences": summary_items,
        "alignments": alignments
    }

# =========================
# Joint generation with JSON schema
# =========================
def summarize_with_citations(document: str, *, max_completion_tokens: int = MAX_COMPLETION_TOKENS) -> Dict[str, Union[str, dict]]:
    # Split sentences and trim prompt size
    doc_sents_full = _split_sentences(document)
    doc_sents_for_prompt = _pack_sentences_for_prompt(doc_sents_full, max_chars=18000, max_items=400)

    user_content = USER_PROMPT_TEMPLATE.format(
        sentences_json=json.dumps(doc_sents_for_prompt, ensure_ascii=False, indent=2),
        doc=document
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            response_format={"type": "json_schema", "json_schema": SUMMARY_WITH_CITATIONS_SCHEMA},
            max_tokens=max_completion_tokens,
            temperature=TEMPERATURE,
        )
        out = _safe_json_load(resp.choices[0].message.content or "{}")
    except OpenAIError:
        out = {}

    # Validate and repair model JSON
    # Ensure top-level keys
    if not isinstance(out, dict):
        out = {}
    summary_text = (out.get("summary_text") or "").strip()
    summary_sentences = out.get("summary_sentences") or []
    alignments = out.get("alignments") or []

    # Fallback if summary_text empty
    if not summary_text:
        # Concatenate first sentences
        summary_text = " ".join(doc_sents_full[:3])[:1000] or document[:600]

    # Rebuild alignments if missing
    def _rebuild_summary_sentences(text: str) -> List[Dict]:
        sents = _split_sentences(text)
        return [{"id": i + 1, "text": s} for i, s in enumerate(sents)]

    if not isinstance(summary_sentences, list) or not summary_sentences:
        summary_sentences = _rebuild_summary_sentences(summary_text)

    id_set = {item.get("id") for item in summary_sentences if isinstance(item, dict)}
    if not isinstance(alignments, list) or len(alignments) != len(summary_sentences):
        # Full alignment fallback
        built = _heuristic_align(summary_text, doc_sents_full)
        return {
            "generated_summary": built["summary_text"],
            "prompt_mode": "summary_with_citations",
            "explanation": {
                "summary_sentences": built["summary_sentences"],
                "alignments": built["alignments"]
            }
        }

    # Sanitize alignment entries
    cleaned_alignments = []
    total_doc = len(doc_sents_full)
    for ali in alignments:
        if not isinstance(ali, dict):
            continue
        sid = ali.get("summary_id")
        if sid not in id_set:
            # Skip invalid alignment ids
            cleaned_alignments.append(None)
            continue
        support = ali.get("support") or []
        new_support = []
        for sup in support[:3]:
            try:
                idx = int(sup.get("index"))
                if 0 <= idx < total_doc:
                    txt = sup.get("text") or doc_sents_full[idx]
                    new_support.append({"index": idx, "text": _truncate(txt)})
            except Exception:
                continue
        # Heuristic support sentence
        if not new_support:
            # Pick closest source sentence
            summ_text = next((x["text"] for x in summary_sentences if x["id"] == sid), "")
            scored = sorted([(j, _jaccard(summ_text, t)) for j, t in enumerate(doc_sents_full)],
                            key=lambda x: x[1], reverse=True)
            if scored and scored[0][1] > 0.0:
                j = int(scored[0][0])
                new_support = [{"index": j, "text": _truncate(doc_sents_full[j])}]
        cleaned_alignments.append({
            "summary_id": int(sid),
            "support": new_support,
            "importance_reason": (ali.get("importance_reason") or "key point of the document"),
            "support_strength": int(ali.get("support_strength") or (3 if new_support else 1))
        })

    # Rebuild alignments if still invalid
    if any(a is None for a in cleaned_alignments) or len(cleaned_alignments) != len(summary_sentences):
        built = _heuristic_align(summary_text, doc_sents_full)
        return {
            "generated_summary": built["summary_text"],
            "prompt_mode": "summary_with_citations",
            "explanation": {
                "summary_sentences": built["summary_sentences"],
                "alignments": built["alignments"]
            }
        }

    return {
        "generated_summary": summary_text,
        "prompt_mode": "summary_with_citations",
        "explanation": {
            "summary_sentences": summary_sentences,
            "alignments": cleaned_alignments
        }
    }

# =========================
BASE_USER_PROMPT_TEMPLATE = (
    "You are a skilled analyst tasked with producing a concise and accurate summary from the given text.\n"
    "The summary must preserve all essential facts, maintain logical flow, and avoid introducing information not present in the text.\n"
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
        return {"generated_summary": (resp.choices[0].message.content or "").strip(), "prompt_mode": "base", "explanation": None}
    except OpenAIError as e:
        # Simple fallback
        text = " ".join(_split_sentences(document)[:3])[:1000] or document[:600]
        return {"generated_summary": text, "prompt_mode": "minimal_fallback", "explanation": {"error": str(e)}}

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

def _preview(text: str, n: int = PREVIEW_CHARS) -> str:
    text = text or ""
    return text if len(text) <= n else text[:n] + "..."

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
                entry["explanation"] = None
                continue

            try:
                if prompt_mode == "summary_with_citations":
                    res = summarize_with_citations(doc, max_completion_tokens=MAX_COMPLETION_TOKENS)
                else:
                    res = summarize_base(doc, max_completion_tokens=MAX_COMPLETION_TOKENS)

                entry["generated_summary"] = res.get("generated_summary", "")
                entry["prompt_mode"] = res.get("prompt_mode", prompt_mode)
                entry["explanation"] = res.get("explanation")
            except Exception as e:
                summ = " ".join(_split_sentences(doc)[:3])[:1000] or doc[:600]
                heur = _heuristic_align(summ, _split_sentences(doc))
                entry["generated_summary"] = summ
                entry["prompt_mode"] = "minimal_fallback"
                entry["explanation"] = {"summary_sentences": heur["summary_sentences"], "alignments": heur["alignments"], "error": str(e)}

            if LOG_EVERY > 0 and (i + 1) % LOG_EVERY == 0:
                tqdm.write(f"[{i+1}/{len(data)}] preview: { _preview(entry.get('generated_summary','')) }")

        out_path = make_output_path(input_path)
        save_json(out_path, data)
        print(f"Saved: {out_path}")

if __name__ == "__main__":
    if not all([AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT]):
        raise SystemExit(
            "Set AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, and AZURE_OPENAI_DEPLOYMENT."
        )
    process_files(INPUT_FILES, prompt_mode=PROMPT_MODE)
