#!/usr/bin/env python3
"""
Name That LLM - Can Writing Style Reveal Which Claude Wrote It?
================================================================
Companion data : seyitkaangunes/ntl-extra-api-passages on Kaggle
                 (4,998 passages, 5 Claude models, 1,000 shared prompts).
Reference model: zbigniewkirchner/ntl-qwen3-8b-lora-claude-head - a Qwen3-8B
                 LoRA whose special "within-Claude head" exists precisely
                 because telling Claude models apart is the hard part of the
                 Name That LLM competition (their head: 0.69 accuracy on
                 true Claude rows). This project asks how far INTERPRETABLE
                 stylometry + TF-IDF baselines get on the same sub-problem.

Honest evaluation: the same 1,000 prompts were answered by every model, so
a random split leaks prompt/topic information. Headline numbers therefore
use a prompt-GROUPED split (no prompt appears in both train and test);
random-split numbers are reported beside them to show the leakage effect.
Run:  python analysis.py
"""
import json
import re
import time
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
CH, OUT = BASE / "charts", BASE / "outputs"
CH.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
NAVY, AMBER, GREY, RED = "#1B3A5C", "#E8590C", "#8A94A6", "#C92A2A"
plt.rcParams.update({"axes.edgecolor": "#CCCCCC", "axes.grid": True,
                     "grid.color": "#E8E8E8", "font.size": 10})

cands = [BASE / "data" / "extra" / "ntl_extra_passages_claude.csv"]
if Path("/kaggle/input").exists():
    cands += list(Path("/kaggle/input").rglob("ntl_extra_passages_claude.csv"))
src = next((p for p in cands if p.exists()), None)
assert src is not None, "ntl_extra_passages_claude.csv not found"
df = pd.read_csv(src)
print("rows:", len(df), "| models:", df.model.nunique(), "| prompts:", df.prompt_id.nunique())
S = {"rows": int(len(df)), "models": sorted(df.model.unique().tolist()),
     "prompts": int(df.prompt_id.nunique())}

# ------------------------------------------------------------ stylometry
HEDGES = ["may", "might", "often", "typically", "generally", "tend", "tends",
          "usually", "sometimes", "arguably", "perhaps", "likely"]
TRANSITIONS = ["however", "moreover", "furthermore", "nevertheless",
               "consequently", "in contrast", "for example", "in other words",
               "on the other hand", "as a result", "in fact", "notably"]
FIRST_PERSON = ["i", "we", "our", "us", "my"]

def style_features(text):
    t = str(text)
    low = t.lower()
    words = re.findall(r"[a-z']+", low)
    nw = max(len(words), 1)
    sents = [s for s in re.split(r"[.!?]+", t) if s.strip()]
    ns = max(len(sents), 1)
    vocab = Counter(words)
    f = {
        "n_words": nw,
        "avg_word_len": float(np.mean([len(w) for w in words])) if words else 0,
        "avg_sent_len": nw / ns,
        "n_sents": ns,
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
        "number_per100": 100 * len(re.findall(r"\d", t)) / nw,
        "contraction_per100": 100 * len(re.findall(r"\b\w+'(?:t|re|s|ve|ll|d|m)\b", low)) / nw,
        "first_person_per100": 100 * sum(vocab[w] for w in FIRST_PERSON if w in vocab) / nw,
        "hedge_per100": 100 * sum(vocab[w] for w in HEDGES if w in vocab) / nw,
        "transition_per100": 100 * sum(low.count(w) for w in TRANSITIONS) / nw,
    }
    return f

t0 = time.time()
sf = pd.DataFrame([style_features(t) for t in df.text])
X_style = sf.to_numpy(float)
STYLE_COLS = list(sf.columns)
print(f"style features done in {time.time()-t0:.0f}s")
style_stats = sf.assign(model=df.model.values).groupby("model").mean().round(3)
style_stats.to_csv(OUT / "style_stats_by_model.csv")

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
for ax, col, title in zip(axes,
                          ["emdash_per100", "avg_sent_len", "type_token_ratio"],
                          ["Em dashes per 100 words", "Avg sentence length (words)",
                           "Vocabulary richness (TTR)"]):
    style_stats[col].plot(kind="bar", ax=ax, color=NAVY)
    ax.set_title(title, fontsize=9); ax.set_xlabel("")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=7)
fig.suptitle("Writing-style fingerprints by model")
fig.tight_layout(); fig.savefig(CH / "style_fingerprints.png", dpi=130); plt.close(fig)

y = df.model.to_numpy()
groups = df.prompt_id.to_numpy()

# ------------------------------------------------------------ splits
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
itr_r, ite_r = next(sss.split(X_style, y))
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
itr_g, ite_g = next(gss.split(X_style, y, groups))
S["test_rows_random"] = int(len(ite_r)); S["test_rows_grouped"] = int(len(ite_g))
S["test_prompts_grouped"] = int(len(np.unique(groups[ite_g])))

def run(name, make, X, split_pair):
    itr, ite = split_pair
    mdl = make(); mdl.fit(X[itr], y[itr]); pred = mdl.predict(X[ite])
    return {"model": name, "accuracy": round(accuracy_score(y[ite], pred), 4),
            "balanced_accuracy": round(balanced_accuracy_score(y[ite], pred), 4),
            "macro_f1": round(f1_score(y[ite], pred, average="macro"), 4)}, pred, ite

def lr_style():
    return Pipeline([("sc", StandardScaler()),
                     ("lr", LogisticRegression(max_iter=2000, C=1.0))])
def rf_style():
    return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)

rows, preds = [], {}
for split_name, pair in [("random", (itr_r, ite_r)), ("grouped_by_prompt", (itr_g, ite_g))]:
    for name, make in [("Style + Logistic Regression", lr_style),
                       ("Style + Random Forest", rf_style)]:
        r, pred, ite = run(name, make, X_style, pair)
        r["split"] = split_name; rows.append(r); preds[(name, split_name)] = (pred, ite)
        print(r)

texts = df.text.to_numpy()
def tfidf_lr(kind):
    if kind == "word":
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
    else:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                              max_features=20000, sublinear_tf=True)
    return Pipeline([("tf", vec), ("lr", LogisticRegression(max_iter=2000, C=4.0))])

tfidf_models = {}
for split_name, pair in [("random", (itr_r, ite_r)), ("grouped_by_prompt", (itr_g, ite_g))]:
    for kind in ["word", "char"]:
        name = f"TF-IDF {kind} + Logistic Regression"
        r, pred, ite = run(name, lambda k=kind: tfidf_lr(k), texts, pair)
        r["split"] = split_name; rows.append(r); preds[(name, split_name)] = (pred, ite)
        print(r)
        if split_name == "grouped_by_prompt":
            itr, _ = pair
            m = tfidf_lr(kind); m.fit(texts[itr], y[itr]); tfidf_models[kind] = m

res = pd.DataFrame(rows)
res.to_csv(OUT / "model_results.csv", index=False)

fig, ax = plt.subplots(figsize=(8.6, 4.4))
piv = res.pivot(index="model", columns="split", values="balanced_accuracy")
piv.plot(kind="bar", ax=ax, color=[GREY, RED])
ax.axhline(0.2, color=NAVY, ls="--", lw=1)
ax.text(0, 0.21, "chance = 0.20", fontsize=8, color=NAVY)
ax.set_ylabel("Balanced accuracy"); ax.set_xlabel("")
ax.set_title("Grouped split (unseen prompts) is the honest test - and TF-IDF scores higher there")
plt.setp(ax.get_xticklabels(), rotation=12, ha="right", fontsize=8)
fig.tight_layout(); fig.savefig(CH / "split_comparison.png", dpi=130); plt.close(fig)

# confusion of the best grouped model
grp = res[res.split == "grouped_by_prompt"].sort_values("balanced_accuracy", ascending=False)
best = grp.iloc[0]
S["best_grouped_model"] = str(best.model)
S["best_grouped_balanced_accuracy"] = float(best.balanced_accuracy)
S["best_random_balanced_accuracy"] = float(
    res[(res.model == best.model) & (res.split == "random")].balanced_accuracy.iloc[0])
pred, ite = preds[(str(best.model), "grouped_by_prompt")]
labels = sorted(df.model.unique())
cm = confusion_matrix(y[ite], pred, labels=labels)
pd.DataFrame(cm, index=labels, columns=labels).to_csv(OUT / "confusion_matrix.csv")
fig, ax = plt.subplots(figsize=(6.4, 5.4))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(labels)), [l.replace("claude-", "") for l in labels], rotation=30, ha="left", fontsize=8)
ax.set_yticks(range(len(labels)), [l.replace("claude-", "") for l in labels], fontsize=8)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title(f"Confusion matrix - {best.model} (grouped split)")
fig.tight_layout(); fig.savefig(CH / "confusion_matrix.png", dpi=130); plt.close(fig)

# top TF-IDF words per model (from grouped word model)
if "word" in tfidf_models:
    m = tfidf_models["word"]
    feats = np.array(m.named_steps["tf"].get_feature_names_out())
    coef = m.named_steps["lr"].coef_
    tops = {}
    for i, lab in enumerate(m.named_steps["lr"].classes_):
        tops[lab] = ", ".join(feats[np.argsort(coef[i])[::-1][:12]])
    pd.Series(tops).to_csv(OUT / "top_words_per_model.csv", header=["top_words"])
    S["top_words"] = tops

imp = pd.Series(RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
                .fit(X_style, y).feature_importances_, index=STYLE_COLS).sort_values(ascending=False)
imp.to_csv(OUT / "style_feature_importance.csv", header=["importance"])
S["top_style_features"] = imp.head(6).round(4).to_dict()
fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.barh(imp.index[::-1], imp.values[::-1], color=NAVY)
ax.set_title("Which style features separate the models (Random Forest)")
fig.tight_layout(); fig.savefig(CH / "style_importance.png", dpi=130); plt.close(fig)

(OUT / "summary.json").write_text(json.dumps(S, indent=1, default=str))
print(json.dumps(S, indent=1, default=str))
print("DONE")
