# Name That LLM: Can Writing Style Reveal Which Claude Wrote It?

![Python](https://img.shields.io/badge/Python-3.11-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![Kaggle](https://img.shields.io/badge/Data-Kaggle-20BEFF) ![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

In Kaggle's **Name That LLM** competition, the task is to identify which LLM wrote a passage. The hardest part is telling models from the **same family** apart: a public Qwen3-8B LoRA built for the competition (`zbigniewkirchner/ntl-qwen3-8b-lora-claude-head`) adds a dedicated **within-Claude head** for exactly this reason and reaches **0.69 accuracy** on true Claude rows with learned representations.

This project asks the interpretable version of the same question: **how far do hand-crafted stylometry and TF-IDF baselines get at telling five Claude models apart, using only their writing?** Data: the competition's companion dataset **Extra API Passages** (`seyitkaangunes/ntl-extra-api-passages`), **4,998 passages** from **5 Claude models** (Opus 4.6, Opus 4.8, Opus 5, Sonnet 5, Fable 5; 1,000 each), all answering the **same 1,000 prompts** across 17 domains, about 120 words per passage.

## Headline result

On the honest **prompt-grouped split** (200 prompts, 998 passages, held out entirely; chance = 0.20):

| Model | Balanced accuracy (grouped) | Balanced accuracy (random split) |
|---|---|---|
| TF-IDF char (3-5 grams) + Logistic Regression | **0.464** | 0.324 |
| TF-IDF word (1-2 grams) + Logistic Regression | **0.464** | 0.281 |
| Style features + Logistic Regression | 0.387 | 0.352 |
| Style features + Random Forest | 0.354 | 0.369 |
| *Reference: Qwen3-8B LoRA within-Claude head* | *0.69* | *n/a* |

Interpretable methods capture real signal (2.3x chance) but stay well below a fine-tuned 8B model's learned representations. That gap, measured cleanly, is the point of the project.

## The split is a finding, not a footnote

Because every prompt was answered by all five models, a random split puts the same prompts in train and test. TF-IDF then wastes capacity on **topic words that appear with all five labels**, which actively misleads it (0.28 to 0.32). The grouped split forbids that shortcut and TF-IDF jumps to 0.46. Stylometry, which ignores topic by design, barely moves between splits (0.35 to 0.39). **How you split matters as much as which model you pick.**

![Split comparison](charts/split_comparison.png)

## Style fingerprints

![Style fingerprints](charts/style_fingerprints.png)

Per-model habits (means): Sonnet 5 writes the longest passages (125.6 words) and the most commas (9.0 per 100 words); Opus 4.6 writes the longest sentences (27.5 words); Opus 5 uses the most em dashes (1.21 per 100 words); Fable 5 has the richest vocabulary (type-token ratio 0.794) and hedges the most (0.28 per 100 words). The strongest separating style features overall: comma rate, average word length, average sentence length, hapax ratio, vocabulary richness, and passage length.

![Style feature importance](charts/style_importance.png)

## Confusion: who is mistaken for whom

![Confusion matrix](charts/confusion_matrix.png)

**Opus 5 is the easiest** to recognise (129 of 198 grouped-test passages correct, about 65 percent). **Fable 5 is the hardest** (65 of 198, about 33 percent). The most confused pair is **Opus 4.8 and Fable 5**, in both directions (39 and 38 passages).

Top wording signals per model (TF-IDF coefficients) include discourse habits rather than topics, for example Fable 5 leaning on "strangely" and "remarkably", Sonnet 5 on contractions ("isn", "doesn"), and Opus 5 on narrative connectives ("so", "went").

## Limitations

* Passages are short (about 120 words) and come from one prompt set written to mimic the competition's style; results describe these five Claude models on this prompt distribution, not LLM identification in general.
* The passages are synthetic (API-generated), as is the competition setup they support.
* The reference 0.69 comes from the LoRA author's own validation (539 held-out competition rows); it is a different, larger test bed, so treat it as context, not a same-split benchmark.

## Run it

Kaggle: run the published notebook, [Name That LLM: Which Claude Wrote It?](https://www.kaggle.com/code/andikapratamazaid/name-that-llm-which-claude-wrote-it) (dataset `seyitkaangunes/ntl-extra-api-passages` attached; it locates the CSV under `/kaggle/input` automatically, CPU only).

Local:
```bash
pip install pandas numpy matplotlib scikit-learn
python analysis.py   # reads data/extra/ntl_extra_passages_claude.csv
```

## Files

| Path | What it is |
|---|---|
| `notebooks/name_that_llm_claude_fingerprint.ipynb` | Executed notebook (Kaggle-ready) |
| `analysis.py` | Full pipeline: stylometry, both splits, four models, charts, outputs |
| `build_notebook.py` | Builds the notebook |
| `charts/` | Style fingerprints, split comparison, confusion matrix, style importance |
| `outputs/` | Model results, confusion matrix, style stats, top words per model, summary JSON |
| `data/extra/` | The Extra API Passages CSVs as downloaded from Kaggle |

Data: Kaggle, `seyitkaangunes/ntl-extra-api-passages`. Reference model: Kaggle, `zbigniewkirchner/ntl-qwen3-8b-lora-claude-head` (Apache 2.0). Analysis by Andika Pratama Zaid.
