# analysis for to yap or not to yap
#
# put these in one folder (default: results/), from the LAST version of each kaggle notebook:
#   scores_human.jsonl
#   gen_*.jsonl, internal_*.jsonl, scores_<model>_t*.jsonl   (from run_gemma and run_llama)
# then run from src/:
#   uv add statsmodels scikit-learn scipy matplotlib     (only once)
#   uv run analyze.py results
# everything is written to analysis/

import glob
import json
import os
import re
import sys
import warnings
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import skew, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "results"
CORPUS = "corpus_prompts.tsv"
OUT = "analysis"
os.makedirs(OUT, exist_ok=True)

JUDGES = ["bloom", "mgpt", "kn"]
FEATS = [
    "bits_per_word",
    "sd",
    "local_var",
    "sent_var",
    "within_sent_var",
    "skew",
    "tail",
    "peak_pos",
    "trend",
]
KEY_FEATS = ["bits_per_word", "sd", "local_var", "sent_var", "trend"]


def read_jsonl(path):
    records = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            records.append(json.loads(line))
    return records


# ---------------------------------------------------------------- features


def to_words(pairs):
    # a new word starts at a token beginning with a space (Ġ), a newline (Ċ) or ▁ (gemma).
    # word surprisal = sum of its tokens. also remember which words end a sentence.
    words, ends = [], []
    for tok, bits in pairs:
        if not words or tok[:1] in ("Ġ", "Ċ", "▁"):
            words.append(bits)
            ends.append(False)
        else:
            words[-1] += bits
        # "à¥¤" is how the hindi full stop looks in bloom/mgpt/llama tokens
        if tok.rstrip("\"')").endswith((".", "!", "?", "।", "à¥¤")):
            ends[-1] = True
    return words, ends


def features(pairs):
    words, ends = to_words(pairs)
    if len(words) < 20:
        return None
    s = np.array(words)
    pos = np.linspace(0, 1, len(s))

    # split into sentences
    sentences, current = [], []
    for w, end in zip(words, ends):
        current.append(w)
        if end:
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    long_ones = [x for x in sentences if len(x) >= 3]

    f = {
        "n_words": len(s),
        "bits_per_word": s.mean(),
        "sd": s.std(),
        "local_var": np.mean(np.diff(s) ** 2),  # meister et al. 2021
        "sent_var": np.var([np.mean(x) for x in sentences]),
        "within_sent_var": np.mean([np.var(x) for x in long_ones])
        if long_ones
        else np.nan,
        "skew": skew(s),
        "tail": np.mean(s > s.mean() + 2 * s.std()),  # share of very surprising words
        # where in the sentence the most surprising word is (0 = start, 1 = end)
        "peak_pos": np.mean([np.argmax(x) / (len(x) - 1) for x in long_ones])
        if long_ones
        else np.nan,
        "trend": np.polyfit(pos, s, 1)[0],  # does surprisal go up or down over the text
    }
    # mean surprisal in each tenth of the text, for the plot
    for d, part in enumerate(np.array_split(s, 10)):
        f[f"d{d}"] = part.mean()
    return f


def lexical(text):
    words = text.split()
    first = [w.lower() for w in words[:300]]  # same length for every text
    counts = np.array(sorted(Counter(w.lower() for w in words).values(), reverse=True))
    ranks = np.arange(1, len(counts) + 1)
    return {
        "ttr": len(set(first)) / max(len(first), 1),
        "zipf": np.polyfit(np.log(ranks), np.log(counts), 1)[0]
        if len(counts) > 10
        else np.nan,
    }


# ---------------------------------------------------------------- load everything

print("loading...")
rows = []  # one row per text and judge
texts = {}  # text_id -> text


def add(model, temperature, rec, judge, pairs):
    f = features(pairs)
    if f is None:
        return
    f.update(
        text_id=f"{model}|{temperature}|{rec['doc_id']}",
        doc_id=rec["doc_id"],
        lang=rec["lang"],
        genre=rec["genre"],
        model=model,
        temperature=temperature,
        judge=judge,
    )
    rows.append(f)


# human texts (they count as temperature 1.0, the normal setting)
corpus = pd.read_csv(CORPUS, sep="\t", dtype=str, keep_default_na=False).set_index(
    "doc_id"
)
for rec in read_jsonl(os.path.join(RESULTS, "scores_human.jsonl")):
    for judge in JUDGES:
        # the human scoring notebook names these bloom_pairs etc.
        add("human", 1.0, rec, judge, rec.get(judge) or rec[judge + "_pairs"])
    texts[f"human|1.0|{rec['doc_id']}"] = corpus.loc[rec["doc_id"], "human_cont"]

# machine texts, scored by the external judges
for path in sorted(glob.glob(os.path.join(RESULTS, "scores_*_t*.jsonl"))):
    for rec in read_jsonl(path):
        for judge in JUDGES:
            add(rec["model"], float(rec["temperature"]), rec, judge, rec[judge])

# machine texts themselves, and why some were dropped
drops = []
for path in sorted(glob.glob(os.path.join(RESULTS, "gen_*_t*.jsonl"))):
    name, temperature = re.match(
        r"gen_(.+)_t([\d.]+)\.jsonl", os.path.basename(path)
    ).groups()
    for rec in read_jsonl(path):
        if rec["filter"]:
            drops += [
                {"model": name, "temperature": temperature, "reason": r}
                for r in rec["filter"]
            ]
        else:
            texts[f"{name}|{float(temperature)}|{rec['doc_id']}"] = rec["cont"]
gens = Counter()
for path in glob.glob(os.path.join(RESULTS, "gen_*_t*.jsonl")):
    gens[os.path.basename(path)] = len(read_jsonl(path))
if drops:
    pd.DataFrame(drops).value_counts().rename("count").to_csv(f"{OUT}/filter_drops.csv")
print("generated:", dict(gens))

# internal judge: each generator scoring its own texts and the human texts
for path in sorted(glob.glob(os.path.join(RESULTS, "internal_*.jsonl"))):
    for rec in read_jsonl(path):
        if rec["source"] == "human":
            add("human", 1.0, rec, "internal-" + rec["judge"], rec["pairs"])
        else:
            add(
                rec["judge"],
                float(rec["source"][1:]),
                rec,
                "internal-" + rec["judge"],
                rec["pairs"],
            )

feats = pd.DataFrame(rows)
feats["is_ai"] = (feats.model != "human").astype(int)
feats["family"] = feats.model.str.split("-").str[0]  # human / gemma / llama
feats["tuned"] = feats.model.map(
    lambda m: "human" if m == "human" else m.split("-")[1]
)  # base / it

# bloom stops at 2048 tokens: drop bloom rows that cover much less than the kn judge
n = feats.pivot_table(index="text_id", columns="judge", values="n_words")
cut = n.index[n["bloom"] < 0.9 * n["kn"]]
print(len(cut), "texts cut short for bloom, left out for bloom:", list(cut))
feats = feats[~((feats.judge == "bloom") & feats.text_id.isin(cut))]

feats.to_csv(f"{OUT}/features.csv", index=False)
print(len(feats), "rows,", feats.text_id.nunique(), "texts")

# the main comparison uses temperature 1.0 and the external judges
main = feats[(feats.temperature == 1.0) & feats.judge.isin(JUDGES)]


# ---------------------------------------------------------------- descriptive tables

table = main.groupby(["judge", "lang", "genre", "model"])[FEATS].mean().round(3)
table.to_csv(f"{OUT}/means_by_subset.csv")
main.groupby(["judge", "lang", "model"])[FEATS].mean().round(3).to_csv(
    f"{OUT}/means_by_lang.csv"
)
print("\nbits per word, sd and local variance (bloom):")
print(
    main[main.judge == "bloom"]
    .groupby(["lang", "model"])[["bits_per_word", "sd", "local_var"]]
    .mean()
    .round(2)
)

# how much the judges agree on which texts are surprising
agree = []
wide = main.pivot_table(
    index=["text_id", "lang"], columns="judge", values="bits_per_word"
).reset_index()
for lang in ["en", "hi"]:
    w = wide[wide.lang == lang]
    for a, b in [("bloom", "mgpt"), ("bloom", "kn"), ("mgpt", "kn")]:
        ok = w[[a, b]].dropna()
        agree.append(
            {
                "lang": lang,
                "judges": f"{a}-{b}",
                "spearman": round(spearmanr(ok[a], ok[b])[0], 3),
            }
        )
pd.DataFrame(agree).to_csv(f"{OUT}/judge_agreement.csv", index=False)

# internal judge: is a model less surprised by its own text than by the human text?
internal = feats[feats.judge.str.startswith("internal-")]
internal.groupby(["judge", "model", "temperature", "lang"])[
    ["bits_per_word", "sd", "local_var"]
].mean().round(3).to_csv(f"{OUT}/internal_judge.csv")


# without machine texts scored by bloom/mgpt/kn, only the tables above are possible
if not (main.is_ai == 1).any():
    print("\ninternal judge means:")
    print(internal.groupby(["judge", "lang", "model", "temperature"])[
        ["bits_per_word", "sd", "local_var"]].mean().round(3))
    print("\nno bloom/mgpt/kn scores for machine texts yet: skipping regressions, classifier and plots")
    sys.exit(0)


# ---------------------------------------------------------------- regressions (rq1-3)


def mixed(formula, data):
    # mixed-effects regression with the prompt as a random effect
    try:
        fit = smf.mixedlm(formula, data, groups=data["doc_id"]).fit()
        return pd.DataFrame({"coef": fit.params, "se": fit.bse, "p": fit.pvalues})
    except Exception as e:
        print("   failed:", formula, e)
        return pd.DataFrame()


print("\nregressions...")
results = []
for judge in JUDGES:
    d = main[main.judge == judge].copy()
    low = feats[(feats.judge == judge) & (feats.model != "human")].copy()
    low = low[
        low.doc_id.isin(low[low.temperature == 0.7].doc_id)
    ]  # prompts that have both temperatures
    for feat in KEY_FEATS:
        # z-scores, so coefficients are in standard deviations and comparable
        for x in (d, low):
            x["y"] = (x[feat] - d[feat].mean()) / d[feat].std()
        ai = d[d.is_ai == 1]
        models = {
            "rq1 each model vs human": mixed(
                "y ~ C(model, Treatment('human')) + lang + genre", d
            ),
            "rq2 instruct vs base": mixed(
                "y ~ C(tuned, Treatment('base')) + family + lang + genre", ai
            ),
            "rq2 decoding check": mixed(
                "y ~ C(tuned, Treatment('base')) * C(temperature) + family", low
            ),
            "rq3 ai x language/genre": mixed("y ~ is_ai * lang + is_ai * genre", d),
        }
        for rq, r in models.items():
            r = r.reset_index().rename(columns={"index": "term"})
            r["rq"], r["judge"], r["feature"] = rq, judge, feat
            results.append(r)
reg = pd.concat(results)
reg = reg[reg.term != "Group Var"]
reg[["rq", "judge", "feature", "term", "coef", "se", "p"]].round(4).to_csv(
    f"{OUT}/regressions.csv", index=False
)


# ---------------------------------------------------------------- classifier (rq4)

print("\nclassifier...")
# one row per text: features from all three external judges + lexical features
X = main.pivot_table(index="text_id", columns="judge", values=FEATS)
X.columns = [f"{judge}_{feat}" for feat, judge in X.columns]
meta = main.drop_duplicates("text_id").set_index("text_id")[
    ["doc_id", "lang", "genre", "model", "is_ai"]
]
lex = pd.DataFrame({t: lexical(texts[t]) for t in X.index if t in texts}).T
data = X.join(meta).join(lex)
data["text"] = [texts.get(t, "") for t in data.index]
data["n_words"] = data.text.str.split().str.len()
data = data.dropna().reset_index()
cols = [c for c in data.columns if c.split("_")[0] in JUDGES] + ["ttr", "zipf"]
y = data.is_ai.values
print(len(data), "texts for the classifier,", y.sum(), "machine")


def logistic():
    return make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")
    )


def bayes():
    return make_pipeline(StandardScaler(), GaussianNB())


def tfidf():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000),
        LogisticRegression(max_iter=3000, class_weight="balanced"),
    )


def score(truth, pred):
    p, r, f, _ = precision_recall_fscore_support(
        truth, pred, average="binary", zero_division=0
    )
    macro = precision_recall_fscore_support(
        truth, pred, average="macro", zero_division=0
    )[2]
    human = truth == 0
    return {
        "precision": p,
        "recall": r,
        "f1": f,
        "macro_f1": macro,
        "false_alarm": (pred[human] == 1).mean() if human.any() else np.nan,
    }


def cv(make, d, use):
    # 5-fold cross-validation, the human and machine texts of one prompt stay in the same fold
    x = d["text"] if use == "text" else d[use]
    return cross_val_predict(
        make(), x, d.is_ai.values, groups=d.doc_id, cv=GroupKFold(5)
    )


scores = []
for subset in ["all models"] + sorted(m for m in data.model.unique() if m != "human"):
    d = data if subset == "all models" else data[data.model.isin([subset, "human"])]
    for name, make, use in [
        ("naive bayes", bayes, cols),
        ("logistic", logistic, cols),
        ("tf-idf", tfidf, "text"),
    ]:
        pred = cv(make, d, use)
        scores.append(
            {"machine texts": subset, "classifier": name, **score(d.is_ai.values, pred)}
        )
        if subset == "all models":
            cm = confusion_matrix(d.is_ai.values, pred)
            pd.DataFrame(
                cm, index=["human", "machine"], columns=["said human", "said machine"]
            ).to_csv(f"{OUT}/confusion_{name.replace(' ', '_')}.csv")
            if name == "logistic":
                data["pred"] = pred
pd.DataFrame(scores).round(3).to_csv(f"{OUT}/classifier.csv", index=False)
print(pd.DataFrame(scores).round(3))

# which features matter: logistic weights (on z-scores)
clf = logistic().fit(data[cols], y)
weights = pd.Series(clf[-1].coef_[0], index=cols).sort_values(key=abs, ascending=False)
weights.round(3).to_csv(f"{OUT}/feature_weights.csv", header=["weight"])

# ablation: how much f1 drops when one group of features is left out
groups = {f"judge {j}": [c for c in cols if c.startswith(j + "_")] for j in JUDGES}
groups.update(
    {
        "mean surprisal": [c for c in cols if c.endswith("bits_per_word")],
        "uid (variance)": [
            c for c in cols if c.endswith(("_sd", "local_var", "sent_var"))
        ],
        "distribution shape": [c for c in cols if c.endswith(("skew", "tail"))],
        "position and trend": [c for c in cols if c.endswith(("peak_pos", "trend"))],
        "lexical": ["ttr", "zipf"],
    }
)
full = score(y, cv(logistic, data, cols))["macro_f1"]
ablation = []
for name, drop in groups.items():
    keep = [c for c in cols if c not in drop]
    ablation.append(
        {"left out": name, "macro_f1": score(y, cv(logistic, data, keep))["macro_f1"]}
    )
ablation = pd.DataFrame(ablation)
ablation["drop"] = full - ablation.macro_f1
ablation.round(3).sort_values("drop", ascending=False).to_csv(
    f"{OUT}/ablation.csv", index=False
)

# transfer: train on one part, test on another
transfer = []


def test(name, train, tst):
    for clf_name, make, use in [
        ("logistic", logistic, cols),
        ("tf-idf", tfidf, "text"),
    ]:
        x = data["text"] if use == "text" else data[use]
        model = make().fit(x[train], y[train])
        transfer.append(
            {
                "test": name,
                "classifier": clf_name,
                **score(y[tst], model.predict(x[tst])),
            }
        )


test("english -> hindi", (data.lang == "en").values, (data.lang == "hi").values)
test("hindi -> english", (data.lang == "hi").values, (data.lang == "en").values)
for genre in data.genre.unique():
    test(
        f"other genres -> {genre}",
        (data.genre != genre).values,
        (data.genre == genre).values,
    )
# unseen model: hold out 20% of the prompts, train without that model, test on it
rng = np.random.RandomState(42)
docs = data.doc_id.unique()
held = data.doc_id.isin(rng.choice(docs, len(docs) // 5, replace=False)).values
for m in sorted(m for m in data.model.unique() if m != "human"):
    test(
        f"unseen model {m}",
        ~held & (data.model != m).values,
        held & data.model.isin([m, "human"]).values,
    )
pd.DataFrame(transfer).round(3).to_csv(f"{OUT}/transfer.csv", index=False)

# error analysis: where does the pooled logistic classifier go wrong
data["correct"] = data.pred == data.is_ai
data["length"] = pd.qcut(
    data.n_words, 4, labels=["shortest", "short", "long", "longest"]
)
errors = []
for col in ["lang", "genre", "model", "length"]:
    g = data.groupby(col, observed=True)
    e = pd.DataFrame({"accuracy": g.correct.mean(), "n": g.size()})
    e["false_alarm"] = data[data.is_ai == 0].groupby(col, observed=True).pred.mean()
    e.index = [f"{col}={v}" for v in e.index]
    errors.append(e)
pd.concat(errors).round(3).to_csv(f"{OUT}/errors.csv")


# ---------------------------------------------------------------- plots

b = main[main.judge == "bloom"]
order = ["human"] + sorted(m for m in b.model.unique() if m != "human")
for feat in ["bits_per_word", "local_var"]:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, lang in zip(axes, ["en", "hi"]):
        m = (
            b[b.lang == lang]
            .groupby(["genre", "model"])[feat]
            .mean()
            .unstack()
            .reindex(columns=order)
        )
        m.plot.bar(ax=ax, rot=0)
        ax.set_title(f"{lang}: {feat} (bloom)")
    plt.tight_layout()
    plt.savefig(f"{OUT}/{feat}.png", dpi=150)
    plt.close()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, lang in zip(axes, ["en", "hi"]):
    m = b[b.lang == lang].groupby("model")[[f"d{d}" for d in range(10)]].mean()
    for model in [x for x in order if x in m.index]:
        ax.plot(range(1, 11), m.loc[model], marker="o", label=model)
    ax.set_title(f"{lang}: surprisal across the text (bloom)")
    ax.set_xlabel("tenth of the text")
    ax.set_ylabel("bits per word")
    ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/trend.png", dpi=150)
plt.close()

print(f"\ndone, everything is in {OUT}/")