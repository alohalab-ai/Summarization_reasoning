# -*- coding: utf-8 -*-
"""
Evaluate predictions in output/: ROUGE, BERTScore, SummaC, AlignScore.

Usage:
  python eval.py
  python eval.py output/
"""

import os
import re
import sys
import glob
import json
import math
import time
import statistics
from typing import List, Tuple, Dict, Optional, Any

from tqdm import tqdm

# =========================
# Config (alignscore + summac)
# =========================
ALIGN_CONFIG = {
    "PATTERN": "*_pred.json",
    "RECURSIVE": False,
    "CKPT_PATH": os.getenv("ALIGNScore_CKPT", "./models/AlignScore-base.ckpt"),
    "MODEL": "roberta-base",
    "BATCH_SIZE": 32,
    "DEVICE": "cuda",
    "EVALUATION_MODE": "bin",
    "OUT": "alignscore_summary.json",
    "STRICT": False,
}

SUMMAC_CONFIG = {
    "USE_ZS": False,                 # True = SummaCZS, False = SummaCConv
    "GRANULARITY": "sentence",       # "sentence" or "full"
    "DEVICE": "cuda",               # "cuda" or "cpu"
    "MODEL_NAME": "vitc",           # ZS: any path; Conv: only "vitc"
    "START_FILE": os.getenv("SUMMAC_START_FILE", "./models/summac_conv_vitc_sent_perc_e.bin"),
    "TOKEN": os.getenv("HF_TOKEN", ""),
}

# =========================
# ROUGE (metrics_2_std.py)
# =========================

def rouge_clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def rouge_load_data(file_path: str):
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            return json.load(file)
    except (FileNotFoundError, json.JSONDecodeError):
        print(f"Error: Failed to load {file_path}.")
        return []


def calculate_rouge_score(summary, generated_summary):
    from rouge import Rouge

    rouge = Rouge()

    if isinstance(summary, list):
        golden_text = " ".join(summary)
    else:
        golden_text = str(summary)

    if isinstance(generated_summary, list):
        generated_text = " ".join(generated_summary)
    else:
        generated_text = str(generated_summary)

    golden_text = rouge_clean_text(golden_text)
    generated_text = rouge_clean_text(generated_text)

    if not golden_text or not generated_text:
        return {"rouge-1": 0.0, "rouge-2": 0.0, "rouge-l": 0.0, "rouge_average": 0.0}

    try:
        scores = rouge.get_scores(generated_text, golden_text, avg=True)
        rouge_1 = float(scores['rouge-1']['f'])
        rouge_2 = float(scores['rouge-2']['f'])
        rouge_l = float(scores['rouge-l']['f'])
        rouge_average = (rouge_1 + rouge_2 + rouge_l) / 3.0
        return {"rouge-1": rouge_1, "rouge-2": rouge_2, "rouge-l": rouge_l, "rouge_average": rouge_average}
    except Exception as e:
        print(f"Error calculating ROUGE scores: {e}")
        return {"rouge-1": 0.0, "rouge-2": 0.0, "rouge-l": 0.0, "rouge_average": 0.0}


def safe_stdev(values: List[float]) -> float:
    vals = [float(v) for v in values if v is not None]
    if len(vals) < 2:
        return 0.0
    try:
        return float(statistics.stdev(vals))
    except Exception:
        return 0.0


def format_mean_std(mean: float, std: float, decimals: int = 4) -> str:
    return f"{mean:.{decimals}f}±{std:.{decimals}f}"


def run_rouge_with_std(input_directory: str) -> None:
    json_files = glob.glob(os.path.join(input_directory, "*.json"))
    if not json_files:
        print("No JSON files found in the directory.")
        return

    all_results = {}

    for input_file in json_files:
        print(f"Processing file (ROUGE): {input_file}")
        data = rouge_load_data(input_file)

        if not data or not isinstance(data, list):
            print(f"Warning: File {input_file} is not valid. Skipping.")
            continue

        valid_entries = [
            entry for entry in data
            if "summary" in entry and "generated_summary" in entry
        ]
        if not valid_entries:
            print(f"Warning: No valid entries found in {input_file}. Skipping.")
            continue

        rouge_scores_list = []
        for entry in valid_entries:
            rouge_scores = calculate_rouge_score(entry["summary"], entry["generated_summary"])
            rouge_scores_list.append(rouge_scores)

        metrics = ["rouge-1", "rouge-2", "rouge-l", "rouge_average"]
        values = {m: [r[m] for r in rouge_scores_list] for m in metrics}

        avg_rouge = {
            m: (sum(values[m]) / len(values[m]) if values[m] else 0.0)
            for m in metrics
        }
        std_rouge = {m: safe_stdev(values[m]) for m in metrics}
        mean_std_str = {m: format_mean_std(avg_rouge[m], std_rouge[m]) for m in metrics}

        all_results[os.path.basename(input_file)] = {
            "count": len(valid_entries),
            "average_rouge_scores": avg_rouge,
            "std_rouge_scores": std_rouge,
            "mean_std_formatted": mean_std_str
        }

    output_file = os.path.join(input_directory, "rouge_results_with_std.json")
    try:
        with open(output_file, 'w', encoding='utf-8') as file:
            json.dump(all_results, file, ensure_ascii=False, indent=4)
        print(f"All ROUGE results (mean and std) saved to: {output_file}")
    except IOError as e:
        print(f"Error saving results: {e}")


# =========================
# BERTScore (metric_bertscore_std.py)
# =========================

LANG = "en"
MODEL_TYPE = None
DEVICE = None
BATCH_SIZE = 128
N_THREADS = 8
RESCALE_WITH_BASELINE = False
USE_IDF = False
DECIMALS = 4
MAX_FILES = None


def bert_clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _to_str(x):
    if x is None:
        return ""
    if isinstance(x, list):
        x = " ".join(map(str, x))
    return str(x)


def sample_mean_std(values: List[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    n = len(values)
    mean = sum(values) / n
    if n <= 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, math.sqrt(max(var, 0.0))


def pooled_std(counts: List[int], means: List[float], stds: List[float]) -> float:
    N = sum(counts)
    if N <= 1:
        return 0.0
    M = sum(n * m for n, m in zip(counts, means)) / N
    ss = 0.0
    for n, m, s in zip(counts, means, stds):
        ss += (n - 1) * (s ** 2) + n * ((m - M) ** 2)
    return math.sqrt(max(ss / (N - 1), 0.0))


def format_pm(value: float, std: float, decimals: int = 4) -> str:
    return f"{value:.{decimals}f}±{std:.{decimals}f}"


def load_pairs_from_file(fp: str) -> List[Tuple[Optional[str], Optional[str]]]:
    try:
        data = json.load(open(fp, "r", encoding="utf-8"))
    except Exception as e:
        print(f"[WARN] Failed to load {fp}: {e}")
        return []
    if not isinstance(data, list):
        return []

    pairs: List[Tuple[Optional[str], Optional[str]]] = []
    for row in data:
        if not isinstance(row, dict):
            continue
        ref = bert_clean_text(_to_str(row.get("summary")))
        cand = bert_clean_text(_to_str(row.get("generated_summary")))
        if ref and cand:
            pairs.append((cand, ref))
        else:
            pairs.append((None, None))
    return pairs


def run_bertscore_with_std(input_dir: str) -> None:
    from bert_score import score as bert_score
    from transformers import logging

    logging.set_verbosity_error()

    files = sorted(glob.glob(os.path.join(input_dir, "*.json")))
    if MAX_FILES:
        files = files[:MAX_FILES]
    if not files:
        print("[INFO] No *.json found.")
        return

    all_pairs: List[Tuple[Optional[str], Optional[str]]] = []
    spans: Dict[str, Tuple[int, int]] = {}
    for fp in tqdm(files, desc="Loading & cleaning (BERTScore)"):
        pairs = load_pairs_from_file(fp)
        start = len(all_pairs)
        all_pairs.extend(pairs)
        end = len(all_pairs)
        if end > start:
            spans[fp] = (start, end)

    if not all_pairs:
        print("[INFO] No pairs (even invalid).")
        return

    valid_cands = []
    valid_refs = []
    valid_positions = []
    for idx, (c, r) in enumerate(all_pairs):
        if c is not None and r is not None:
            valid_cands.append(c)
            valid_refs.append(r)
            valid_positions.append(idx)

    print(f"[INFO] Running BERTScore on {len(valid_cands)} valid pairs...")
    f1_valid: List[float] = []
    if valid_cands:
        P, R, F1 = bert_score(
            valid_cands, valid_refs,
            lang=LANG,
            model_type=MODEL_TYPE,
            device=DEVICE,
            batch_size=BATCH_SIZE,
            nthreads=N_THREADS,
            rescale_with_baseline=RESCALE_WITH_BASELINE,
            idf=USE_IDF,
            verbose=True
        )
        f1_valid = [f.item() for f in F1]

    f1_all = [0.0] * len(all_pairs)
    for pos, f in zip(valid_positions, f1_valid):
        f1_all[pos] = f

    results = {}
    group_counts, group_means, group_stds = [], [], []
    for fp in files:
        if fp not in spans:
            continue
        s, e = spans[fp]
        vals = f1_all[s:e]
        cnt = len(vals)
        mean, std = sample_mean_std(vals)
        results[os.path.basename(fp)] = {
            "count": cnt,
            "average_bertscore": round(mean, DECIMALS),
            "std_bertscore": round(std, DECIMALS),
            "mean_std_formatted": {
                "bertscore": format_pm(mean, std, DECIMALS)
            }
        }
        group_counts.append(cnt)
        group_means.append(mean)
        group_stds.append(std)

    if group_counts:
        N = sum(group_counts)
        overall_mean = sum(n * m for n, m in zip(group_counts, group_means)) / N
        overall_std = pooled_std(group_counts, group_means, group_stds)
        results["_OVERALL_"] = {
            "count": int(N),
            "average_bertscore": round(overall_mean, DECIMALS),
            "std_bertscore": round(overall_std, DECIMALS),
            "mean_std_formatted": {
                "bertscore": format_pm(overall_mean, overall_std, DECIMALS)
            }
        }

    out_path = os.path.join(input_dir, "bertscore_results_with_std.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    print(f"[OK] Saved to {out_path}")


# =========================
# SummaC (SummaC.py)
# =========================

def run_summac(input_dir: str) -> None:
    from summac.model_summac import SummaCConv, SummaCZS
    from huggingface_hub import login

    token = SUMMAC_CONFIG["TOKEN"]
    if token:
        login(token=token)

    if SUMMAC_CONFIG["USE_ZS"]:
        model = SummaCZS(
            granularity=SUMMAC_CONFIG["GRANULARITY"],
            model_name=SUMMAC_CONFIG["MODEL_NAME"],
            device=SUMMAC_CONFIG["DEVICE"],
        )
    else:
        model = SummaCConv(
            models=[SUMMAC_CONFIG["MODEL_NAME"]],
            bins="percentile",
            granularity=SUMMAC_CONFIG["GRANULARITY"],
            nli_labels="e",
            device=SUMMAC_CONFIG["DEVICE"],
            start_file=SUMMAC_CONFIG["START_FILE"],
            agg="mean",
        )

    json_files = [
        os.path.join(input_dir, f)
        for f in os.listdir(input_dir)
        if f.endswith('.json')
    ]
    file_level_results = {}

    for file_path in tqdm(json_files, desc="SummaC files"):
        file_name = os.path.basename(file_path)
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if not isinstance(data, list):
                raise ValueError("File is not a JSON list")
            if not any(isinstance(item, dict) and "document" in item and "generated_summary" in item for item in data):
                raise ValueError("Missing document or generated_summary")
        except Exception as e:
            print(f"Warning: skip file {file_name}: {e}")
            continue

        documents = []
        summaries = []

        for entry in tqdm(data, desc=f"SummaC {file_name}"):
            try:
                doc = entry.get("document", "").strip()
                summary = entry.get("generated_summary", "").strip()
                if not doc or not summary:
                    continue
                documents.append(doc)
                summaries.append(summary)
            except Exception as e:
                print(f"Warning: skip entry (bad structure): {e}")
                continue

        if not documents:
            print(f"Warning: no valid entries in {file_name}, skip")
            continue

        try:
            print(f"Running SummaC on {len(documents)} pairs")
            start_time = time.time()

            results = model.score(documents, summaries)

            end_time = time.time()
            elapsed = end_time - start_time
            print(f"SummaC done in {elapsed:.2f}s")

            scores = results["scores"]
            avg_score = sum(scores) / len(scores)

            file_level_results[file_name] = {
                "total_examples": len(scores),
                "average_summac_score": round(avg_score, 4),
                "evaluation_time_seconds": round(elapsed, 2),
                "granularity": SUMMAC_CONFIG["GRANULARITY"],
                "model_type": "SummaCZS" if SUMMAC_CONFIG["USE_ZS"] else "SummaCConv",
            }

        except Exception as e:
            print(f"Warning: SummaC failed for {file_name}: {e}")
            continue

    out_path = os.path.join(input_dir, "summac_file_scores_entrylevel.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(file_level_results, f, ensure_ascii=False, indent=2)

    print("SummaC complete; wrote summac_file_scores_entrylevel.json")


# =========================
# AlignScore (alignscore_eval.py)
# =========================

def align_load_json_file(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def align_extract_pairs(obj: Any) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []

    def try_collect(item: Any) -> None:
        if not isinstance(item, dict):
            return
        if "document" in item and "generated_summary" in item:
            doc = item.get("document")
            summ = item.get("generated_summary")
            if isinstance(doc, str) and isinstance(summ, str) and doc.strip() and summ.strip():
                pairs.append((doc, summ))

    if isinstance(obj, list):
        for it in obj:
            try_collect(it)
    elif isinstance(obj, dict):
        for v in obj.values():
            if isinstance(v, list):
                for it in v:
                    try_collect(it)
            else:
                try_collect(v)
    return pairs


def run_alignscore(input_dir: str) -> None:
    try:
        from alignscore import AlignScore
    except Exception as e:
        raise RuntimeError(
            "alignscore package not found. Install with: pip install alignscore. Error: {}".format(e)
        )

    pattern = ALIGN_CONFIG["PATTERN"]
    recursive = ALIGN_CONFIG["RECURSIVE"]
    if recursive:
        if not pattern.startswith("**/"):
            pattern = "**/" + pattern

    files = sorted(glob.glob(os.path.join(input_dir, pattern), recursive=recursive))
    if not files:
        print(f"No files matching {ALIGN_CONFIG['PATTERN']} (recursive={recursive})")
        return

    print(f"Found {len(files)} files:")
    for fp in files:
        print(" -", fp)

    scorer = AlignScore(
        model=ALIGN_CONFIG["MODEL"],
        batch_size=ALIGN_CONFIG["BATCH_SIZE"],
        device=ALIGN_CONFIG["DEVICE"],
        ckpt_path=ALIGN_CONFIG["CKPT_PATH"],
        evaluation_mode=ALIGN_CONFIG["EVALUATION_MODE"],
    )

    results = {}
    for fp in files:
        try:
            data = align_load_json_file(fp)
        except Exception as e:
            if ALIGN_CONFIG["STRICT"]:
                raise
            print(f"Warning: read failed, skip {fp}: {e}")
            continue

        pairs = align_extract_pairs(data)
        if not pairs:
            msg = f"Warning: no valid (document, generated_summary) pairs in {fp}"
            if ALIGN_CONFIG["STRICT"]:
                raise ValueError(msg)
            print(msg)  # alignment warning
            continue

        contexts = [d for d, _ in pairs]
        claims = [s for _, s in pairs]

        try:
            scores = scorer.score(contexts=contexts, claims=claims)
        except Exception as e:
            if ALIGN_CONFIG["STRICT"]:
                raise
            print(f"Warning: AlignScore failed for {fp}: {e}")
            continue

        if not scores:
            print(f"Warning: no AlignScore scores for {fp}")
            continue

        avg = float(statistics.fmean(scores))
        results[os.path.basename(fp)] = {
            "avg_alignscore": round(avg, 6),
            "n": len(scores),
        }
        print(f"Done {os.path.basename(fp)} -> avg={results[os.path.basename(fp)]['avg_alignscore']} (n={len(scores)})")

    out_path = os.path.join(input_dir, ALIGN_CONFIG["OUT"])
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nWrote {ALIGN_CONFIG['OUT']} ({len(results)} files)")


def main() -> None:
    if len(sys.argv) > 1:
        input_dir = sys.argv[1]
    else:
        input_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

    run_rouge_with_std(input_dir)
    run_bertscore_with_std(input_dir)
    run_summac(input_dir)
    run_alignscore(input_dir)


if __name__ == "__main__":
    main()
