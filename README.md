# Understanding LLM Reasoning for Abstractive Summarization

Official code release for our ACL 2026 Findings paper on [arXiv:2512.03503](https://arxiv.org/abs/2512.03503).

**Haohan Yuan, Haopeng Zhang** — ALOHA Lab, University of Hawaii at Manoa

---

## About the paper

Reasoning techniques such as Chain-of-Thought and Self-Consistency work well on math and logic, but their value for **abstractive summarization** has been largely assumed rather than tested. We conduct the first large-scale study of **8 explicit reasoning strategies** and **3 Large Reasoning Models (LRMs)** across **8 diverse datasets**, measuring both summary quality and factual faithfulness.

**Main takeaways**

- Reasoning is **not a universal win** — a simple Vanilla prompt often matches or beats complex strategies, especially in few-shot settings.
- There is a **quality–faithfulness trade-off**: explicit methods (SC, IR) improve fluency and reference-based scores but can hallucinate more; LRMs (o1, o3, GPT-5) favor factual grounding.
- Increasing an LRM's internal **thinking budget does not improve** factual consistency — and can hurt it.

### Framework (Figure 1)

We group explicit reasoning into three schemes: **Augmentation** (CoT, Cite, E2A, QAG), **Organization** (Deco, Plan), and **Reflection** (IR, SC).

![Figure 1: Overview of the eight reasoning prompting strategies](./assets/fig1_framework.png)

*Figure 1: Overview of the eight reasoning prompting strategies in our unified framework.*

### Key findings

**When reasoning helps.** The impact of reasoning is highly context-dependent. In 0-shot settings, explicit methods such as SC and IR often lead on reference-based **quality** (BERTScore), while LRMs like GPT-5 lead on **faithfulness** (SummaC). Figure 2 compares both dimensions across 0-shot and 2-shot settings.

![Figure 2a: Overall BERTScore 0-shot vs 2-shot](./assets/fig2_overall_bertscore.png)

*Figure 2a: Overall BERTScore (summary quality) across methods in 0-shot vs. 2-shot settings.*

![Figure 2b: Overall SummaC 0-shot vs 2-shot](./assets/fig3_overall_summac.png)

*Figure 2b: Overall SummaC (factual faithfulness) across methods in 0-shot vs. 2-shot settings.*

**Quality vs. faithfulness trade-off.** We observe a statistically significant negative correlation between reference-based quality and factual faithfulness: explicit reasoning methods tend to cluster at higher BERTScore but lower AlignScore, whereas LRMs shift toward higher faithfulness at some cost to reference-based quality. Figure 3 visualizes this trade-off directly.

![Figure 3: Quality vs faithfulness trade-off](./assets/fig2_quality_vs_faithfulness.png)

*Figure 3: Trade-off between summary quality (BERTScore, x-axis) and factual faithfulness (AlignScore, y-axis). Explicit reasoning methods (e.g., SC, IR, CoT) favor quality; LRMs (o1, o3, GPT-5) favor faithfulness.*

> Full paper figures and LaTeX sources are in the parent project's `Summ_Reasoning/` directory.

---

## Project layout

```
Github/
├── assets/         # Paper figures used in this README
├── data/           # 8 test sets (100 samples each)
├── scripts/        # Generation scripts (one per strategy family)
├── eval.py         # ROUGE, BERTScore, SummaC, AlignScore
├── output/         # Predictions (gitignored; created at runtime)
├── requirements.txt
└── .env.example
```

## Setup

```bash
cd Github
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env   # then fill in API keys
```

**External models** (not included in this repo):

- [AlignScore](https://github.com/yuh-zha/AlignScore) checkpoint → set `ALIGNScore_CKPT` in `.env` or place at `./models/AlignScore-base.ckpt`
- SummaC Conv weights → set `SUMMAC_START_FILE` or place at `./models/summac_conv_vitc_sent_perc_e.bin`

## Run generation

Run all commands from the **`Github/`** directory. Scripts exit with a clear error if required API keys are missing.

| Strategy | Paper name | Script | `PROMPT_MODE` |
|----------|------------|--------|---------------|
| Vanilla | BASE | `scripts/llm_openai.py` | `base` |
| CoT | COT | `scripts/llm_openai.py` | `cot` |
| Plan | PLAN | `scripts/openai_planning.py` | `plan` |
| IR | IR | `scripts/openai_summit.py` | `iterative_refine` |
| SC | SC | `scripts/openai_consistency.py` | `self_consistent` |
| E2A | E2A | `scripts/openai_ex_abs.py` | (default) |
| QAG | QAG | `scripts/openai_qa.py` | `qa_guided` |
| Deco | Deco | `scripts/openai_decomposition.py` | `two_stage_merge` |
| Cite | Cite | `scripts/openai_rag.py` | (default) |

**Example — Vanilla on CNN/DM (Azure OpenAI):**

```powershell
$env:PROMPT_MODE = "base"
$env:INPUT_PATHS = "data/cnndm_test_100.json"
python scripts/llm_openai.py
```

Predictions are written to `output/` as `*_pred.json`.

## Evaluate

```bash
python eval.py output/
```

Produces ROUGE, BERTScore, SummaC, and AlignScore summaries under `output/`.

## Datasets

| File | Domain |
|------|--------|
| `cnndm_test_100.json` | News |
| `multinews_test_100.json` | Multi-document news |
| `reddit_test_100.json` | Social media |
| `samsum_test_100.json` | Dialogue |
| `wikihow_test_100.json` | Knowledge / how-to |
| `arxiv_test_100.json` | Scientific papers |
| `booksum_test_100.json` | Narrative / novels |
| `scigen_test_100.json` | Scientific tables |

Each file is a JSON list of `{"document": "...", "summary": "..."}`.

## Citation

```bibtex
@article{yuan2025understanding,
  title={Understanding LLM Reasoning for Abstractive Summarization},
  author={Yuan, Haohan and Zhang, Haopeng},
  journal={arXiv preprint arXiv:2512.03503},
  year={2025}
}
```

## License

Research code release. See paper for details.
