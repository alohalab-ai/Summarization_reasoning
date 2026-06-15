# -*- coding: utf-8 -*-
"""QA-guided summarization: plan questions, answer with evidence, then summarize."""

import os
import json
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

MAX_COMPLETION_TOKENS = int(os.getenv("MAX_COMPLETION_TOKENS", "2000"))
LOG_EVERY = int(os.getenv("LOG_EVERY", "40"))
PREVIEW_CHARS = int(os.getenv("PREVIEW_CHARS", "900"))
TEMPERATURE = 0
# PROMPT_MODE
PROMPT_MODE = os.getenv("PROMPT_MODE", "qa_guided").lower()
assert PROMPT_MODE in {"qa_guided", "base"}
RUN_TAG = "QAG" if PROMPT_MODE == "qa_guided" else "BASE"

# =========================
# Input and output
# =========================
INPUT_FILES: List[Union[Dict[str, str], str]] = [
    {"path": r"./data/cnndm_test_100.json"},
    {"path": r"./data/reddit_test_100.json"},
    {"path": r"./data/samsum_test_100.json"},
    {"path": r"./data/scigen_test_100.json"},
    {"path": r"./data/wikihow_test_100.json"},
    {"path": r"./data/multinews_test_100.json"},
    {"path": r"./data/booksum_test_100.json"},
    {"path": r"./data/arxiv_test_100.json"},
]
OUTPUT_DIR = r"./output/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def make_output_path(input_path: str) -> str:
    base = os.path.splitext(os.path.basename(input_path))[0]
    safe_deploy = (AZURE_OPENAI_DEPLOYMENT or 'model').replace(" ", "-").replace("/", "_").replace(":", "_")
    return os.path.join(OUTPUT_DIR, f"{base}_{safe_deploy}_{RUN_TAG}_pred.json")

# =========================
# Azure Client
# =========================
client = AzureOpenAI(
    api_version=AZURE_OPENAI_API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
)

# =========================
# Function
# =========================
def _split_sentences(text: str) -> List[str]:
    raw = re.split(r'(?<=[\.!\?。？！])\s+|\n+', (text or "").strip())
    return [s.strip() for s in raw if len(s.strip()) >= 2]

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

def _fallback_summary(document: str) -> str:
    sents = _split_sentences(document)
    return " ".join(sents[:3])[:1200] or document[:800]

# =========================
# Stage 1: question planning
# =========================
STAGE1_SYSTEM = (
    "You are a question planner for summarization. "
    "Read the document and write the exact questions you need to ask to extract its summary facts. Each question must be document-specific."
    "Return ONLY JSON that matches the schema."
)

STAGE1_USER_TEMPLATE = (
    "FACETS (for reference; pick only what fits; you may add 'other'):\n"
    "[ topic, key_pts, entities, timeline, numbers, details, outcomes, tone, "
    "  challenges, insights, audience, methods, reasons, limitations, actions, changes, comparisons, other ]\n\n"
    "TASK\n"
    "Read the DOCUMENT and propose a focused set of concrete, answerable questions (not generic templates). "
    "Aim for coverage first (what/why/so-what/who/when/where/how much), then depth. "
    "Choose the budget adaptively by length/complexity (usually 6–12, fewer for short texts, more for longer ones).\n\n"
    "SCORING you must consider when proposing:\n"
    "- answerability (from the document alone),\n"
    "- utility for final summary (improves faithfulness/coverage/coherence),\n"
    "- novelty (low overlap with other questions).\n\n"
    "RETURN JSON with fields: budget (int) and questions (array of objects with keys: "
    "id, facet, question, why_useful (<=20 words), predicted_answer_type).\n"
    "Use the same language as the DOCUMENT. No extra text outside JSON.\n\n"
    "DOCUMENT:\n{doc}\n"
)

STAGE1_SCHEMA = {
    "name": "qa_plan_schema",
    "schema": {
        "type": "object",
        "properties": {
            "budget": {"type": "integer"},
            "questions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "facet": {"type": "string"},
                        "question": {"type": "string"},
                        "why_useful": {"type": "string"},
                        "predicted_answer_type": {"type": "string"}
                    },
                    "required": ["id", "facet", "question", "why_useful", "predicted_answer_type"]
                }
            }
        },
        "required": ["budget", "questions"]
    }
}

def run_plan_q(document: str) -> Dict:
    messages = [
        {"role": "system", "content": STAGE1_SYSTEM},
        {"role": "user", "content": STAGE1_USER_TEMPLATE.format(doc=document)},
    ]
    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            response_format={"type": "json_schema", "json_schema": STAGE1_SCHEMA},
            max_tokens=MAX_COMPLETION_TOKENS,
            temperature=TEMPERATURE
        )
        data = _safe_json_load(resp.choices[0].message.content or "{}")
    except OpenAIError:
        data = {}

    # Default question set if plan missing
    if not isinstance(data, dict) or not data.get("questions"):
        sents = _split_sentences(document)
        short = " ".join(sents[:2]) if sents else document[:200]
        data = {
            "budget": 6,
            "questions": [
                {"id": "Q1", "facet": "topic",      "question": "What is the central topic or focus?", "why_useful": "sets scope", "predicted_answer_type": "span"},
                {"id": "Q2", "facet": "key_pts",    "question": "What are the main points or claims?", "why_useful": "coverage", "predicted_answer_type": "list"},
                {"id": "Q3", "facet": "entities",   "question": "Who are the key entities and roles?", "why_useful": "who does what", "predicted_answer_type": "list"},
                {"id": "Q4", "facet": "timeline",   "question": "What is the timeline or sequence?", "why_useful": "coherence", "predicted_answer_type": "event"},
                {"id": "Q5", "facet": "numbers",    "question": "What important numbers or dates appear?", "why_useful": "precision", "predicted_answer_type": "number"},
                {"id": "Q6", "facet": "outcomes",   "question": "What outcomes, decisions, or impacts are stated?", "why_useful": "so-what", "predicted_answer_type": "decision"}
            ],
            "_fallback_hint": short
        }
    return data

# =========================
# Stage 2: answer with evidence
# =========================
STAGE2_SYSTEM = (
    "You answer the proposed questions using ONLY the document and provide compact evidence and confidence. "
    "Return ONLY JSON that matches the schema."
)

STAGE2_USER_TEMPLATE = (
    "You are given a DOCUMENT and QUESTIONS (JSON). "
    "Answer each question precisely and concisely in the same language as the DOCUMENT.\n\n"
    "RETURN (JSON only):\n"
    "{{\n"
    '  "answers": [\n'
    '    {{ "id": "Q1", "question": "...", "answer": "...", '
    '       "evidence": ["snippet 1","snippet 2"], "confidence": 1 }}\n'
    "  ],\n"
    '  "unanswerable": ["Qx", "..."]\n'
    "}}\n"
    "Rules: use only the DOCUMENT; cite 1–3 short evidence snippets (verbatim or light paraphrase, <=30 words). "
    "Keep numbers/dates/entities exact; avoid speculation; if unsure, lower confidence.\n\n"
    "DOCUMENT:\n{doc}\n\n"
    "QUESTIONS:\n{plan_json}\n"
)


STAGE2_SCHEMA = {
    "name": "qa_answers_schema",
    "schema": {
        "type": "object",
        "properties": {
            "answers": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "question": {"type": "string"},
                        "answer": {"type": "string"},
                        "evidence": {"type": "array", "items": {"type": "string"}},
                        "confidence": {"type": "integer", "minimum": 1, "maximum": 5}
                    },
                    "required": ["id", "question", "answer", "evidence", "confidence"]
                }
            },
            "unanswerable": {"type": "array", "items": {"type": "string"}}
        },
        "required": ["answers"]
    }
}

def run_answer_evi(document: str, plan_json: Dict) -> Dict:
    messages = [
        {"role": "system", "content": STAGE2_SYSTEM},
        {"role": "user", "content": STAGE2_USER_TEMPLATE.format(
            doc=document,
            plan_json=json.dumps(plan_json, ensure_ascii=False, indent=2)
        )},
    ]
    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            response_format={"type": "json_schema", "json_schema": STAGE2_SCHEMA},
            max_tokens=MAX_COMPLETION_TOKENS,
            temperature=TEMPERATURE,
        )
        data = _safe_json_load(resp.choices[0].message.content or "{}")
    except OpenAIError:
        data = {}

    # Placeholder answers if empty
    if not isinstance(data, dict) or not data.get("answers"):
        answers = []
        for q in plan_json.get("questions", []):
            qid = q.get("id") or "Q?"
            qtext = q.get("question") or ""
            answers.append({
                "id": qid,
                "question": qtext,
                "answer": "",
                "evidence": [],
                "confidence": 1
            })
        data = {"answers": answers, "unanswerable": [a["id"] for a in answers]}
    return data

# =========================
# Stage 3: summarize from QA + document
# =========================
STAGE3_SYSTEM = (
    "You are a summarizer. Use the Q&A table as a structured guide to coverage, and the DOCUMENT as the factual ground truth. "
    "Write a faithful, concise abstractive summary in the same language as the DOCUMENT. "
    "If a Q&A item conflicts with the DOCUMENT, prefer the DOCUMENT or hedge. "
    "Output ONLY the final summary text (no lists, no JSON, no headings)."
)

STAGE3_USER_TEMPLATE = (
    "REQUIREMENTS\n"
    "- Coverage: reflect high-confidence answers across facets (topic, key points, outcomes/decisions, who/what/when, key numbers).\n"
    "- Faithfulness: facts must be supported by the DOCUMENT; resolve contradictions using the DOCUMENT.\n"
    "- Coherence: clear flow (chronology or logic), consistent terminology; avoid redundancy.\n"
    "- Length: as short as possible while covering essentials (no fixed sentence count).\n\n"
    "Q&A TABLE (JSON):\n{answers_json}\n\n"
    "DOCUMENT:\n{doc}\n\n"
    "FINAL SUMMARY:"
)

def run_summarize_from_qa(document: str, answers_json: Dict) -> str:
    messages = [
        {"role": "system", "content": STAGE3_SYSTEM},
        {"role": "user", "content": STAGE3_USER_TEMPLATE.format(
            answers_json=json.dumps(answers_json, ensure_ascii=False, indent=2),
            doc=document
        )},
    ]
    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            max_tokens=MAX_COMPLETION_TOKENS,
            temperature=TEMPERATURE,
        )
        return (resp.choices[0].message.content or "").strip()
    except OpenAIError:
        return _fallback_summary(document)

# =========================
# Base single-stage fallback
# =========================
BASE_USER_PROMPT_TEMPLATE = (
    "You are a skilled analyst tasked with producing a concise and accurate summary from the given text.\n"
    "The summary must preserve all essential facts, maintain logical flow, and avoid introducing information not present in the text.\n"
    "Make it as brief as possible while fully covering the key points.\n\n"
    "Document:\n\n{doc}\n\nSUMMARY:"
)
def summarize_base(document: str) -> Dict[str, Union[str, dict]]:
    messages = [
        {"role": "system", "content": "You are an expert at summarization."},
        {"role": "user", "content": BASE_USER_PROMPT_TEMPLATE.format(doc=document)},
    ]
    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            max_tokens=MAX_COMPLETION_TOKENS,
            temperature=TEMPERATURE,
        )
        return {"generated_summary": (resp.choices[0].message.content or "").strip(), "prompt_mode": "base", "qa_guided": None}
    except OpenAIError as e:
        return {"generated_summary": _fallback_summary(document), "prompt_mode": "minimal_fallback", "qa_guided": {"error": str(e)}}

# =========================
# QA-guided pipeline
# =========================
def summarize_qa_guided(document: str) -> Dict[str, Union[str, dict]]:
    # Plan questions
    plan = run_plan_q(document)

    # Answer with evidence
    answers = run_answer_evi(document, plan)

    # Final summary from QA + document
    final_summary = run_summarize_from_qa(document, answers)
    if not final_summary:
        # Fallback to base summarization
        return summarize_base(document)

    return {
        "generated_summary": final_summary,
        "prompt_mode": "qa_guided",
        "qa_guided": {
            "plan": plan,
            "answers": answers
        }
    }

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
# Batch entry point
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
                entry["qa_guided"] = None
                continue

            try:
                if prompt_mode == "qa_guided":
                    res = summarize_qa_guided(doc)
                else:
                    res = summarize_base(doc)

                entry["generated_summary"] = res.get("generated_summary", "")
                entry["prompt_mode"] = res.get("prompt_mode", prompt_mode)
                entry["qa_guided"] = res.get("qa_guided")
            except Exception as e:
                entry["generated_summary"] = _fallback_summary(doc)
                entry["prompt_mode"] = "minimal_fallback"
                entry["qa_guided"] = {"error": str(e)}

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
