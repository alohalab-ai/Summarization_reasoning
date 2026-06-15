"""Plan-then-write summarization (plan or base mode)."""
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

# Generation parameters
MAX_COMPLETION_TOKENS = int(os.getenv("MAX_COMPLETION_TOKENS", "1000"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))

# PROMPT_MODE: 'base' or 'plan'
PROMPT_MODE = os.getenv("PROMPT_MODE", "plan").lower()
assert PROMPT_MODE in {"base", "plan"}, "PROMPT_MODE must be 'base' or 'plan'"
RUN_TAG = "PLAN" if PROMPT_MODE == "plan" else "BASE"

LOG_EVERY = int(os.getenv("LOG_EVERY", "20"))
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

# Base prompt (single-pass summary)
BASE_USER_PROMPT_TEMPLATE = (
    "You are a skilled analyst tasked with producing a concise and accurate summary from the given text.\n"
    "The summary must preserve all essential facts, maintain logical flow, and avoid introducing information not present in the text.\n"
    "Make it as brief as possible while fully covering the key points.\n\n"
    "Document:\n\n{doc}\n\nSUMMARY:"
)

# Planning then execution
PLANNING_SCHEMA_HINT = """Return ONLY a valid JSON object with keys:
- domain: string  # e.g., news | scientific | knowledge_base | dialogue | social_media | narrative | legal | financial | other
- goal: string
- audience: string
- style: string   # e.g., "concise, neutral", "executive-ready", "matter-of-fact"
- salient_info: string[] (3-5 items)
- length_guidance: string  # adaptive description, e.g., "one tight paragraph", "two short paragraphs if necessary"
"""

PLANNING_PROMPT_TEMPLATE = (
    "You are a summarization planner for a single-document abstractive summary.\n"
    "Infer the document's domain/genre from content (e.g., news, scientific, knowledge_base, dialogue, social_media, narrative, legal, financial, other),\n"
    "and design a minimal plan accordingly. We do NOT want per-section summaries.\n\n"
    "SOURCE (truncated if long):\n{doc}\n\n"
    "Instructions:\n"
    "- Identify the domain (one word or short label).\n"
    "- Clarify the goal of the summary.\n"
    "- Specify the intended audience inferred from the text.\n"
    "- Decide a suitable writing style string (e.g., 'concise, neutral').\n"
    "- Provide 3–5 categories of salient info to cover (e.g., who/what/when/why/impact; or problem/method/results/limitations; etc.).\n"
    "- Provide an adaptive length_guidance based on the document density/complexity (e.g., 'one tight paragraph'; 'two short paragraphs if necessary').\n\n"
    f"{PLANNING_SCHEMA_HINT}"
)

EXECUTION_PROMPT_TEMPLATE = (
    "You are a careful summarizer.\n"
    "Follow the provided PLAN strictly. Produce an abstractive summary with adaptive length.\n"
    "Do NOT output lists, bullets, headings, or metadata. Output the summary text only.\n"
    "Requirements:\n"
    "- Domain context: {domain}\n"
    "- Style: {style}\n"
    "- Cover these salient categories: {salient_list}\n"
    "- Length guidance (adaptive): {length_guidance}\n"
    "- Do not add information not present in the document.\n"
    "- Prefer the minimum length that fully covers the salient information; avoid redundancy.\n\n"
    "DOCUMENT:\n{doc}\n\n"
    "PLAN:\n{plan_json}\n\n"
    "SUMMARY:"
)

# =========================
# Build chat messages (base mode)
# =========================
def build_summarization_messages(document: str) -> List[Dict[str, str]]:
    # Used by base mode only
    user_prompt = BASE_USER_PROMPT_TEMPLATE.format(doc=document)
    return [
        {"role": "system", "content": "You are an expert at summarization."},
        {"role": "user", "content": user_prompt},
    ]

# =========================
# Planning and execution
# =========================
def _first_n_words(text: str, n: int = 400) -> str:
    ws = (text or "").split()
    return " ".join(ws[:n])

def run_planning(document: str) -> Dict[str, Union[str, int, list]]:
    """Non-streaming planning: infer domain and return adaptive plan fields."""
    planning_user = PLANNING_PROMPT_TEMPLATE.format(
        doc=_first_n_words(document, 800)  # Truncate long documents for planning
    )
    messages = [
        {"role": "system", "content": "You design minimal, adaptive plans for abstractive summarization."},
        {"role": "user", "content": planning_user},
    ]

    resp = client.chat.completions.create(
        model=AZURE_OPENAI_DEPLOYMENT,
        messages=messages,
        response_format={"type": "json_object"},
        max_tokens=1024,
        temperature=TEMPERATURE,
    )
    content = resp.choices[0].message.content or "{}"
    try:
        plan_json = json.loads(content)
    except Exception:
        # Fallback JSON parse
        content = content.strip().strip("`")
        l = content.find("{")
        r = content.rfind("}")
        plan_json = json.loads(content[l:r+1]) if (l >= 0 and r >= 0) else {}

    # Default missing plan fields
    if not isinstance(plan_json, dict):
        plan_json = {}
    plan_json.setdefault("domain", "other")
    plan_json.setdefault("goal", "concise abstractive summary")
    plan_json.setdefault("audience", "general reader")
    plan_json.setdefault("style", "concise, neutral")
    salient = plan_json.get("salient_info")
    if not isinstance(salient, list) or not salient:
        salient = ["central topic", "key facts", "important outcomes"]
    plan_json["salient_info"] = salient[:5]
    lg = plan_json.get("length_guidance")
    if not isinstance(lg, str) or not lg.strip():
        # Default adaptive length guidance
        lg = "one tight paragraph; allow two short paragraphs if necessary"
    plan_json["length_guidance"] = lg
    return plan_json

def build_planned_execution_messages(document: str, plan_json: Dict[str, Union[str, int, list]]) -> List[Dict[str, str]]:
    domain = plan_json.get("domain", "other")
    style = plan_json.get("style", "concise, neutral")
    salient_list = ", ".join(plan_json.get("salient_info", []))
    length_guidance = plan_json.get("length_guidance", "one tight paragraph; allow two short paragraphs if necessary")

    user_prompt = EXECUTION_PROMPT_TEMPLATE.format(
        domain=domain,
        style=style,
        salient_list=salient_list,
        length_guidance=length_guidance,
        doc=document,
        plan_json=json.dumps(plan_json, ensure_ascii=False)
    )
    return [
        {"role": "system", "content": "You are an expert at abstractive summarization."},
        {"role": "user", "content": user_prompt},
    ]

# =========================
# Stream consumer (text only)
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

# =========================
# Main inference (plan or base)
# =========================
def summarize_with_stream_normal_model(
    document: str,
    *,
    max_completion_tokens: int = MAX_COMPLETION_TOKENS,
    temperature: float = TEMPERATURE,
    prompt_mode: str = PROMPT_MODE,
) -> Dict[str, Union[str, dict]]:
    if prompt_mode == "plan":
        # Step 1: planning
        plan_json = run_planning(document)
        # Step 2: execute plan
        messages = build_planned_execution_messages(document, plan_json)

        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                stream = client.chat.completions.create(
                    model=AZURE_OPENAI_DEPLOYMENT,
                    messages=messages,
                    stream=True,
                    max_completion_tokens=max_completion_tokens,
                    temperature=TEMPERATURE,
                )
                generated_summary = _consume_stream_no_think(stream)
                return {
                    "generated_summary": generated_summary.strip(),
                    "prompt_mode": "plan",
                    "plan": plan_json,
                }
            except OpenAIError as e:
                last_err = e
                time.sleep(1.5 ** attempt)
        raise RuntimeError(f"Summarization failed after retries: {last_err}")

    # Base mode path
    messages = build_summarization_messages(document)
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            stream = client.chat.completions.create(
                model=AZURE_OPENAI_DEPLOYMENT,
                messages=messages,
                stream=True,
                max_completion_tokens=max_completion_tokens,
                temperature=TEMPERATURE,
            )
            generated_summary = _consume_stream_no_think(stream)
            return {"generated_summary": generated_summary.strip(), "prompt_mode": "base", "plan": None}
        except OpenAIError as e:
            last_err = e
            time.sleep(1.5 ** attempt)

    raise RuntimeError(f"Summarization failed after retries: {last_err}")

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
                entry["plan"] = None
                _maybe_log_example(i, len(data), entry)
                continue

            try:
                res = summarize_with_stream_normal_model(
                    doc,
                    max_completion_tokens=MAX_COMPLETION_TOKENS,
                    # temperature=TEMPERATURE,
                    prompt_mode=prompt_mode,
                )
                entry["generated_summary"] = res.get("generated_summary", "")
                entry["prompt_mode"] = res.get("prompt_mode", prompt_mode)
                entry["plan"] = res.get("plan")
            except Exception as e:
                entry["generated_summary"] = ""
                entry["prompt_mode"] = prompt_mode
                entry["plan"] = None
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
