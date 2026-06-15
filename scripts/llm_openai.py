"""Azure OpenAI runner: Vanilla (base) and Chain-of-Thought (cot) summarization."""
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

# Chat completion limits
MAX_COMPLETION_TOKENS = int(os.getenv("MAX_COMPLETION_TOKENS", "1000"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))

# PROMPT_MODE: 'base' or 'cot'
PROMPT_MODE = os.getenv("PROMPT_MODE", "cot").lower()
assert PROMPT_MODE in {"base", "cot"}, "PROMPT_MODE must be 'base' or 'cot'"
RUN_TAG = "COT" if PROMPT_MODE == "cot" else "BASE"

LOG_EVERY = int(os.getenv("LOG_EVERY", "40"))
PREVIEW_CHARS = int(os.getenv("PREVIEW_CHARS", "1000"))

# =========================
# Input datasets (str path or {path, domain})
# =========================
INPUT_FILES: List[Union[Dict[str, str], str]] = [
    # {"path": r"./data/wikihow_test_100.json", "domain": "knowledge_base"},
    {"path": r"./data/arxiv_test_100.json", "domain": "scientific"},
    {"path": r"./data/scigen_test_100.json", "domain": "scientific"},
    {"path": r"./data/booksum_test_100.json", "domain": "novel"},
    {"path": r"./data/cnndm_test_100.json", "domain": "news"},
    {"path": r"./data/multinews_test_100.json", "domain": "news"},
    {"path": r"./data/reddit_test_100.json", "domain": "social_media"},
    {"path": r"./data/samsum_test_100.json", "domain": "dialogue"},
    # r"./data/another_reddit.json",
]

_INPUT_PATHS_ENV = os.getenv("INPUT_PATHS", "").strip()
if _INPUT_PATHS_ENV:
    INPUT_FILES = [{"path": p.strip()} for p in _INPUT_PATHS_ENV.split(",") if p.strip()]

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

# Base prompt (domain-agnostic)
BASE_USER_PROMPT_TEMPLATE = (
    "You are a skilled analyst tasked with producing a concise and accurate summary from the given text.\n"
    "The summary must preserve all essential facts, maintain logical flow, and avoid introducing information not present in the text.\n"
    "Make it as brief as possible while fully covering the key points.\n\n"
    "Document:\n\n{doc}\n\nSUMMARY:"
)

# COT wrapper with domain-specific internal guidance
COT_WRAPPER_TEMPLATE = (
    "You are a skilled analyst tasked with producing a concise and accurate summary from the given text.\n"
    "The summary must preserve all essential facts, maintain logical flow, and avoid introducing information not present in the text.\n"
    "{domain_block}"
    "Then write ONLY the final summary text (no lists, no bullets, no metadata).\n"
    "Aim to be as concise as possible while preserving essentials.\n\n"
    "Document:\n\n{doc}\n\nSUMMARY:"
)

# Domain-specific COT instruction blocks
COT_INSTRUCTIONS_BY_DOMAIN: Dict[str, str] = {
    "news": (
        "First, internally (do NOT output lists), identify the following to guide your reasoning:\n"
        " - important entities (people, organizations, places)\n"
        " - important dates or time expressions\n"
        " - key events or actions\n"
        " - the outcome or conclusion of these events\n"
        "Writing guidance: Keep chronology clear; avoid speculation; reflect the article's scope and tone.\n"
    ),
    "scientific": (
        "First, internally (do NOT output lists), identify the following to guide your reasoning:\n"
        " - problem/motivation and the prior gap addressed\n"
        " - method/architecture or study design (e.g., RCT/cohort if biomedical)\n"
        " - datasets/experimental setup or PICO (Population, Intervention/Exposure, Comparator, Outcomes) if applicable\n"
        " - main results with exact values (metrics, effect sizes, CI/p-values if present) and key comparisons\n"
        " - contributions/novelty and limitations/assumptions/bias\n"
        "Writing guidance: Preserve exact numbers, units, and statistics; avoid causal claims for non-randomized studies; be compact and factual.\n"
    ),
    "knowledge_base": (  
        "First, internally (do NOT output lists), identify the following to guide your reasoning:\n"
        " - user goal or task being explained\n"
        " - prerequisites and key tools/materials/conditions\n"
        " - major steps or procedures (group related steps; merge trivial sub-steps)\n"
        " - critical cautions, constraints, and troubleshooting tips (if present)\n"
        " - expected outcome and success criteria\n"
        "Writing guidance: Summarize as brief prose (not a step list); keep imperative terms minimal; preserve essential constraints and outcomes.\n"
    ),
    "dialogue": (        # dialogue domain
        "First, internally (do NOT output lists), identify the following to guide your reasoning:\n"
        " - speakers and their roles/relationship (if stated)\n"
        " - main topics/issues discussed and each side’s intent\n"
        " - key decisions, commitments, or action items (assignee and timing if given)\n"
        " - outcome/status at the end of the conversation\n"
        "Writing guidance: Use neutral, compact narration; avoid quoting; prefer outcome- and action-oriented phrasing.\n"
    ),
    "social_media": (    # social media domain
        "First, internally (do NOT output lists), identify the following to guide your reasoning:\n"
        " - main topic, question, or issue discussed in the post/thread\n"
        " - key facts, experiences, or opinions shared by the original poster\n"
        " - notable reactions, advice, or consensus from replies/comments\n"
        " - any resolution, conclusion, or next steps stated\n"
        "Writing guidance: Keep informal tone minimal; summarize as a coherent short paragraph; avoid slang unless essential for meaning.\n"
    ),
    "screenplay": (
        "First, internally (do NOT output lists), identify the following to guide your reasoning:\n"
        " - main characters and their relationships/roles\n"
        " - key events or plot points in chronological order\n"
        " - major conflicts, turning points, or emotional highlights\n"
        " - the resolution or ending status of the story\n"
        " - relevant setting/context details essential for understanding (if present)\n"
        "Writing guidance: Produce a compact narrative-style summary that reads like a short synopsis; keep chronology clear; avoid script formatting or dialogue quotes.\n"
    ),
    "novel": (
        "First, internally (do NOT output lists), identify the following to guide your reasoning:\n"
        " - main characters, their roles, and relationships, including how they evolve across the story\n"
        " - key plot arcs in chronological order, focusing on turning points, conflicts, and resolutions\n"
        " - central themes, motifs, or moral/psychological tensions emphasized by the narrative\n"
        " - setting and atmosphere elements that are essential for understanding the story’s tone and progression\n"
        " - the ending state of main characters and the overarching resolution (if any)\n"
        "Writing guidance: Produce a concise narrative-style summary, similar to a book synopsis; preserve chronology but highlight thematic depth; avoid quotations or stylistic imitation of the text; keep focus on characters’ journeys and major events rather than minor subplots.\n"
    ),
}

DEFAULT_COT_INSTRUCTION = (
    "First, internally (do NOT output lists), identify the key entities, time expressions, events/actions, and outcomes to guide your reasoning.\n"
    "Writing guidance: Be concise and factual; do not add information not present in the text.\n"
)

def build_cot_prompt(document: str, domain: str) -> str:
    instruction = COT_INSTRUCTIONS_BY_DOMAIN.get(domain, DEFAULT_COT_INSTRUCTION)
    return COT_WRAPPER_TEMPLATE.format(domain_block=instruction, doc=document)

# =========================
# Build chat messages
# =========================
def build_summarization_messages(document: str, mode: str, domain: str) -> List[Dict[str, str]]:
    if mode == "cot":
        user_prompt = build_cot_prompt(document, domain)
    else:
        user_prompt = BASE_USER_PROMPT_TEMPLATE.format(doc=document)
    return [
        {"role": "system", "content": "You are an expert at summarization."},
        {"role": "user", "content": user_prompt},
    ]

# =========================
# Streaming summarization
# =========================
def summarize_with_stream_normal_model(
    document: str,
    *,
    domain: str,
    max_completion_tokens: int = MAX_COMPLETION_TOKENS,
    temperature: float = TEMPERATURE,
    prompt_mode: str = PROMPT_MODE,
) -> Dict[str, str]:
    messages = build_summarization_messages(document, prompt_mode, domain)

    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            stream = client.chat.completions.create(
                model=AZURE_OPENAI_DEPLOYMENT,
                messages=messages,
                stream=True,
                max_completion_tokens=max_completion_tokens,
                # temperature=temperature,
            )
            generated_summary = _consume_stream_no_think(stream)
            return {"generated_summary": generated_summary.strip(), "prompt_mode": prompt_mode}
        except OpenAIError as e:
            last_err = e
            time.sleep(1.5 ** attempt)

    raise RuntimeError(f"Summarization failed after retries: {last_err}")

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

def _preview(text: str, n: int) -> str:
    text = text or ""
    return text if len(text) <= n else text[:n] + "..."

def _maybe_log_example(idx: int, total: int, entry: Dict[str, str]) -> None:
    if LOG_EVERY > 0 and (idx + 1) % LOG_EVERY == 0:
        gs = _preview(entry.get("generated_summary", ""), PREVIEW_CHARS)
        tqdm.write(f"[{idx+1}/{total}] generated_summary: {gs}")

# =========================
# Domain inference from filename
# =========================
def _infer_domain_from_filename(path: str) -> str:
    name = os.path.basename(path).lower()
    if "wikihow" in name or "howto" in name or "how_to" in name:
        return "knowledge_base"
    if "samsum" in name or "dialog" in name or "dialogue" in name:
        return "dialogue"
    if "reddit" in name:
        return "social_media"
    if "pubmed" in name or "arxiv" in name or "scientific" in name:
        return "scientific"
    if "multinews" in name or "cnn" in name or "dm" in name or "news" in name:
        return "news"
    # Default domain fallback
    return "news"

def _resolve_path_and_domain(item: Union[Dict[str, str], str]) -> Tuple[str, str]:
    if isinstance(item, dict):
        path = item["path"]
        domain = item.get("domain") or _infer_domain_from_filename(path)
        return path, domain
    # Infer domain from filename when path is str
    return item, _infer_domain_from_filename(item)

# =========================
# Main pipeline
# =========================
def process_files(input_files: List[Union[Dict[str, str], str]], prompt_mode: str = PROMPT_MODE) -> None:
    for input_item in input_files:
        input_path, file_domain = _resolve_path_and_domain(input_item)
        data = load_jsonl_or_json(input_path)
        if not isinstance(data, list):
            raise ValueError(f"{input_path} is not a JSON list.")

        for i, entry in enumerate(tqdm(data, desc=f"Processing {os.path.basename(input_path)} [{RUN_TAG}]")):
            doc = entry.get("document", "")
            # Per-sample domain override
            entry_domain = entry.get("domain", file_domain)

            if not isinstance(doc, str) or not doc.strip():
                entry["generated_summary"] = ""
                entry["prompt_mode"] = prompt_mode
                entry["domain"] = entry_domain
                _maybe_log_example(i, len(data), entry)
                continue

            try:
                res = summarize_with_stream_normal_model(
                    doc,
                    domain=entry_domain,
                    max_completion_tokens=MAX_COMPLETION_TOKENS,
                    # temperature=TEMPERATURE,
                    prompt_mode=prompt_mode,
                )
                entry["generated_summary"] = res["generated_summary"]
                entry["prompt_mode"] = res.get("prompt_mode", prompt_mode)
                entry["domain"] = entry_domain
            except Exception as e:
                entry["generated_summary"] = ""
                entry["prompt_mode"] = prompt_mode
                entry["domain"] = entry_domain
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
