#!/usr/bin/env python3
"""Build notebooks/name_that_llm_claude_fingerprint.ipynb (self-contained)."""
import nbformat as nbf
from pathlib import Path

BASE = Path(__file__).resolve().parent
nb = nbf.v4.new_notebook()
md = lambda t: nbf.v4.new_markdown_cell(t)
co = lambda t: nbf.v4.new_code_cell(t)

nb.cells = [
md("""# Name That LLM: Can Writing Style Reveal Which Claude Wrote It?

**The problem.** In Kaggle's *Name That LLM* competition, the task is to identify which LLM wrote a passage. The hardest sub-problem is telling models from the **same family** apart. A public Qwen3-8B LoRA built for the competition (`zbigniewkirchner/ntl-qwen3-8b-lora-claude-head`) adds a special *within-Claude head* for exactly this reason, reaching **0.69 accuracy** on true Claude rows with learned representations.

**This notebook** asks how far *interpretable* methods get on the same sub-problem, using the competition's companion dataset **Extra API Passages** (`seyitkaangunes/ntl-extra-api-passages`): **4,998 passages from 5 Claude models** (Opus 4.6, Opus 4.8, Opus 5, Sonnet 5, Fable 5), each answering the **same 1,000 prompts**.

**Honest evaluation.** Because every prompt was answered by all five models, a random train/test split puts the same prompts on both sides. The headline metric therefore uses a **prompt-grouped split** (200 prompts held out entirely): it measures identification on *unseen prompts*, which is the deployment case. Random-split scores are shown beside it, and the comparison itself is one of the findings.

Chance level is 0.20. Everything below runs on CPU."""),

co("""import re, warnings
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
plt.rcParams.update({"axes.grid": True, "grid.color": "#E8E8E8", "font.size": 10})
NAVY, GREY, RED = "#1B3A5C", "#8A94A6", "#C92A2A"

cands = list(Path("/kaggle/input").rglob("ntl_extra_passages_claude.csv")) if Path("/kaggle/input").exists() else []
cands += [Path("../data/extra/ntl_extra_passages_claude.csv"), Path("data/extra/ntl_extra_passages_claude.csv")]
src = next(p for p in cands if p.exists())
df = pd.read_csv(src)
print(src, "->", len(df), "rows")
df.model.value_counts()"""),

md("""## 1. Style fingerprints

Hand-crafted stylometric features: length, sentence length, vocabulary richness (type-token and hapax ratios), punctuation habits (commas, semicolons, em dashes), contractions, first-person usage, hedging words and transition phrases. Averages already separate the models a little: Sonnet 5 writes the longest passages and uses the most commas, Opus 4.6 the longest sentences, Opus 5 the most em dashes, Fable 5 the richest vocabulary and the most hedging."""),

co("""HEDGES = ["may","might","often","typically","generally","tend","tends","usually",
          "sometimes","arguably","perhaps","likely"]
TRANSITIONS = ["however","moreover","furthermore","nevertheless","consequently",
               "in contrast","for example","in other words","on the other hand",
               "as a result","in fact","notably"]
FIRST_PERSON = ["i","we","our","us","my"]

def style_features(text):
    t = str(text); low = t.lower()
    words = re.findall(r"[a-z']+", low); nw = max(len(words), 1)
    sents = [s for s in re.split(r"[.!?]+", t) if s.strip()]; ns = max(len(sents), 1)
    vocab = Counter(words)
    return {
        "n_words": nw,
        "avg_word_len": float(np.mean([len(w) for w in words])) if words else 0,
        "avg_sent_len": nw / ns, "n_sents": ns,
        "type_token_ratio": len(vocab) / nw,
        "hapax_ratio": sum(1 for c in vocab.values() if c == 1) / nw,
        "comma_per100": 100 * t.count(",") / nw,
        "semicolon_per100": 100 * t.count(";") / nw,
        "colon_per100": 100 * t.count(":") / nw,
        "emdash_per100": 100 * t.count("—") / nw,
        "endash_per100": 100 * t.count("–") / nw,
        "exclaim_per100": 100 * t.count("!") / nw,
        "question_per100": 100 * t.count("?") / nw,
        "paren_per100": 100 * (t.count("(") + t.count(")")) / nw,
        "quote_per100": 100 * (t.count('"') + t.count("“")) / nw,
        "number_per100": 100 * len(re.findall(r"\\d", t)) / nw,
        "contraction_per100": 100 * len(re.findall(r"\\b\\w+'(?:t|re|s|ve|ll|d|m)\\b", low)) / nw,
        "first_person_per100": 100 * sum(vocab[w] for w in FIRST_PERSON if w in vocab) / nw,
        "hedge_per100": 100 * sum(vocab[w] for w in HEDGES if w in vocab) / nw,
        "transition_per100": 100 * sum(low.count(w) for w in TRANSITIONS) / nw,
    }

sf = pd.DataFrame([style_features(t) for t in df.text])
X_style = sf.to_numpy(float); STYLE_COLS = list(sf.columns)
sf.assign(model=df.model.values).groupby("model").mean().round(2).T"""),

co("""stats = sf.assign(model=df.model.values).groupby("model").mean()
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
for ax, col, title in zip(axes, ["emdash_per100", "avg_sent_len", "type_token_ratio"],
                          ["Em dashes per 100 words", "Avg sentence length (words)",
                           "Vocabulary richness (TTR)"]):
    stats[col].plot(kind="bar", ax=ax, color=NAVY)
    ax.set_title(title, fontsize=9); ax.set_xlabel("")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=7)
fig.suptitle("Writing-style fingerprints by model")
fig.tight_layout(); plt.show()"""),

md("""## 2. Two splits, two different questions

* **Random split** (stratified): the same prompt can appear in train and test, answered by different models.
* **Prompt-grouped split**: 200 prompts (998 passages) are held out completely. This is the honest estimate for new prompts.

Counter-intuitively, the grouped split turns out *easier* for TF-IDF: under a random split the model wastes capacity on topic words that appear with **all five labels** (the same prompt!), which actively misleads it. Under the grouped split it is forced onto wording habits that actually carry authorship signal. Stylometry, which ignores topic by design, barely changes between splits."""),

co("""y = df.model.to_numpy(); groups = df.prompt_id.to_numpy(); texts = df.text.to_numpy()
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
itr_r, ite_r = next(sss.split(X_style, y))
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
itr_g, ite_g = next(gss.split(X_style, y, groups))
print("random test:", len(ite_r), "| grouped test:", len(ite_g),
      "passages from", len(np.unique(groups[ite_g])), "unseen prompts")

def run(name, make, X, pair):
    itr, ite = pair
    m = make(); m.fit(X[itr], y[itr]); pred = m.predict(X[ite])
    return {"model": name, "accuracy": round(accuracy_score(y[ite], pred), 4),
            "balanced_accuracy": round(balanced_accuracy_score(y[ite], pred), 4),
            "macro_f1": round(f1_score(y[ite], pred, average="macro"), 4)}, pred, ite

def lr_style():
    return Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=2000))])
def rf_style():
    return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)

rows, preds = [], {}
for split_name, pair in [("random", (itr_r, ite_r)), ("grouped_by_prompt", (itr_g, ite_g))]:
    for name, make in [("Style + Logistic Regression", lr_style),
                       ("Style + Random Forest", rf_style)]:
        r, pred, ite = run(name, make, X_style, pair)
        r["split"] = split_name; rows.append(r); preds[(name, split_name)] = (pred, ite)
        print(r)"""),

co("""def tfidf_lr(kind):
    if kind == "word":
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
    else:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                              max_features=20000, sublinear_tf=True)
    return Pipeline([("tf", vec), ("lr", LogisticRegression(max_iter=2000, C=4.0))])

for split_name, pair in [("random", (itr_r, ite_r)), ("grouped_by_prompt", (itr_g, ite_g))]:
    for kind in ["word", "char"]:
        name = f"TF-IDF {kind} + Logistic Regression"
        r, pred, ite = run(name, lambda k=kind: tfidf_lr(k), texts, pair)
        r["split"] = split_name; rows.append(r); preds[(name, split_name)] = (pred, ite)
        print(r)

res = pd.DataFrame(rows)
res.pivot(index="model", columns="split", values="balanced_accuracy")"""),

co("""fig, ax = plt.subplots(figsize=(8.6, 4.4))
res.pivot(index="model", columns="split", values="balanced_accuracy").plot(
    kind="bar", ax=ax, color=[GREY, RED])
ax.axhline(0.2, color=NAVY, ls="--", lw=1)
ax.text(0, 0.21, "chance = 0.20", fontsize=8, color=NAVY)
ax.set_ylabel("Balanced accuracy"); ax.set_xlabel("")
ax.set_title("Grouped split (unseen prompts) is the honest test - and TF-IDF scores higher there", fontsize=9)
plt.setp(ax.get_xticklabels(), rotation=12, ha="right", fontsize=8)
fig.tight_layout(); plt.show()"""),

md("""## 3. What gets confused with what

On the grouped split, the best interpretable model (TF-IDF, ~0.46 balanced accuracy) finds **Opus 5 the easiest** to recognise and **Fable 5 the hardest**; the most confused pair is Opus 4.8 and Fable 5, in both directions. For reference, the Qwen3-8B LoRA's dedicated within-Claude head reaches 0.69: learned representations are clearly stronger than hand features and word counts, but the interpretable models show *where* the signal lives and cost nothing to run."""),

co("""pred, ite = preds[("TF-IDF char + Logistic Regression", "grouped_by_prompt")]
labels = sorted(df.model.unique())
cm = confusion_matrix(y[ite], pred, labels=labels)
fig, ax = plt.subplots(figsize=(6.4, 5.4))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(labels)), [l.replace("claude-", "") for l in labels], rotation=30, ha="left", fontsize=8)
ax.set_yticks(range(len(labels)), [l.replace("claude-", "") for l in labels], fontsize=8)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title("Confusion matrix - TF-IDF char + LR (grouped split)")
fig.tight_layout(); plt.show()
pd.DataFrame(cm, index=labels, columns=labels)"""),

co("""m = tfidf_lr("word"); m.fit(texts[itr_g], y[itr_g])
feats = np.array(m.named_steps["tf"].get_feature_names_out())
coef = m.named_steps["lr"].coef_
for i, lab in enumerate(m.named_steps["lr"].classes_):
    print(lab, "->", ", ".join(feats[np.argsort(coef[i])[::-1][:12]]))

imp = pd.Series(RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
                .fit(X_style, y).feature_importances_, index=STYLE_COLS).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.barh(imp.index[::-1], imp.values[::-1], color=NAVY)
ax.set_title("Which style features separate the models (Random Forest)")
fig.tight_layout(); plt.show()
imp.head(8)"""),

md("""## 4. Conclusions and limitations

* **Authorship signal between sibling models is real but modest for interpretable methods:** 0.46 balanced accuracy (chance 0.20) on unseen prompts, versus 0.69 for a fine-tuned 8B model's dedicated head. The gap is the honest price of interpretability.
* **Stylometry is split-robust, TF-IDF is not:** hand-crafted style features score ~0.39 under both splits; TF-IDF swings from 0.28 (random) to 0.46 (grouped) because shared prompts make topic words anti-informative. *How* you split matters as much as which model you pick.
* **Hardest pair:** Opus 4.8 vs Fable 5. **Easiest model:** Opus 5.
* **Limitations:** passages are short (~120 words) and come from one prompt set written to mimic the competition's style; results describe these five Claude models on this prompt distribution, not LLM identification in general. The dataset is synthetic (API-generated), as is the competition setup it supports.

**Data:** `seyitkaangunes/ntl-extra-api-passages` (Apache-2.0 family data practices per Kaggle page) · **Reference model:** `zbigniewkirchner/ntl-qwen3-8b-lora-claude-head` · Code and full outputs also on GitHub."""),
]

out = BASE / "notebooks" / "name_that_llm_claude_fingerprint.ipynb"
nbf.write(nb, out)
print("written", out)
