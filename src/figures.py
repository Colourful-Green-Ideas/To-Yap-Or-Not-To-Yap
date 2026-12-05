# makes the 8 graphs for the report from the tables made by analyze.py
# run from src/ after analyze.py:   uv run figures.py
# reads analysis/ and writes the pictures to data-graphs/

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

A = "analysis"
OUT = "data-graphs"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

# same colour for a model in every graph
COLORS = {"human": "#222222", "gemma-base": "#f4a261", "gemma-it": "#e76f51",
          "llama-base": "#8ecae6", "llama-it": "#219ebc"}
JUDGE_COLORS = {"bloom": "#264653", "mgpt": "#2a9d8f", "kn": "#e9c46a"}
CLF_COLORS = {"naive bayes": "#adb5bd", "logistic": "#264653", "tf-idf": "#e9c46a"}
LANG = {"en": "English", "hi": "Hindi"}
NICE = {"bits_per_word": "bits per word", "sd": "sd of surprisal", "local_var": "local variance",
        "sent_var": "variance across sentences"}

feats = pd.read_csv(f"{A}/features.csv")
# llama-it has only 19 hindi texts, too few to plot, so it is left out of hindi
feats = feats[~((feats.model == "llama-it") & (feats.lang == "hi"))]
main = feats[(feats.temperature == 1.0) & feats.judge.isin(["bloom", "mgpt", "kn"])]
bloom = main[main.judge == "bloom"]
models = [m for m in COLORS if m in set(bloom.model)]
ai = [m for m in models if m != "human"]
reg = pd.read_csv(f"{A}/regressions.csv")


def save(name):
    plt.tight_layout()
    plt.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("saved", name)


def grouped(ax, labels, series, colors=None):
    # grouped bars: one group per label, one bar per name in series
    colors = colors or {}
    names = list(series)
    x = np.arange(len(labels))
    w = 0.8 / len(names)
    for i, name in enumerate(names):
        ax.bar(x + (i - (len(names) - 1) / 2) * w, series[name], w,
               color=colors.get(name, COLORS.get(name)), label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)


def legend_on_top(fig, ax, ncol=5):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=ncol, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.04))


# 1. each model vs human, for all three judges. dots = estimate, lines = 95% interval
r1 = reg[reg.rq == "rq1 each model vs human"]
features4 = ["bits_per_word", "sd", "local_var", "sent_var"]
fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), sharey=True)
for ax, feat in zip(axes, features4):
    for j, judge in enumerate(["bloom", "mgpt", "kn"]):
        for k, m in enumerate(ai):
            row = r1[(r1.judge == judge) & (r1.feature == feat) & r1.term.str.contains(f"[T.{m}]", regex=False)]
            if len(row) == 0:
                continue
            ax.errorbar(row.coef.iloc[0], k + (j - 1) * 0.22, xerr=1.96 * row.se.iloc[0], fmt="o",
                        color=JUDGE_COLORS[judge], capsize=2, label=judge if k == 0 else None)
    ax.axvline(0, color="grey", lw=1, ls="--")
    ax.set_title(NICE[feat])
    ax.set_xlabel("difference from human (sd)")
axes[0].set_yticks(range(len(ai)))
axes[0].set_yticklabels(ai)
legend_on_top(fig, axes[0], ncol=3)
save("1_models_vs_human")


# 2. the gap to human in every subset, in units of the human sd. blue = flatter than human
subsets = [(l, g) for l in ["en", "hi"] for g in ["encyclopedia", "fiction", "news"]]
fig, axes = plt.subplots(1, 2, figsize=(15, 3.8))
for ax, feat in zip(axes, ["sd", "local_var"]):
    grid = np.full((len(ai), len(subsets)), np.nan)
    for j, (l, g) in enumerate(subsets):
        h = bloom[(bloom.lang == l) & (bloom.genre == g) & (bloom.model == "human")][feat]
        for i, m in enumerate(ai):
            x = bloom[(bloom.lang == l) & (bloom.genre == g) & (bloom.model == m)][feat]
            if len(x):
                grid[i, j] = (x.mean() - h.mean()) / h.std()
    im = ax.imshow(grid, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    for i in range(len(ai)):
        for j in range(len(subsets)):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:+.2f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(grid[i, j]) > 1.2 else "black")
    ax.set_xticks(range(len(subsets)))
    ax.set_xticklabels([f"{LANG[l]}\n{g}" for l, g in subsets], fontsize=9)
    ax.set_yticks(range(len(ai)))
    ax.set_yticklabels(ai)
    ax.set_title(f"{NICE[feat]}: model minus human (in human sd)")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="blue = flatter than human")
save("2_gap_by_subset")


# 3. surprisal across the text, in tenths (bloom)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, lang in zip(axes, ["en", "hi"]):
    m = bloom[bloom.lang == lang].groupby("model")[[f"d{d}" for d in range(10)]].mean()
    for model in models:
        if model in m.index:
            ax.plot(range(1, 11), m.loc[model], marker="o", color=COLORS[model], label=model,
                    lw=2.8 if model == "human" else 1.8)
    ax.set_title(f"{LANG[lang]}: surprisal across the text")
    ax.set_xlabel("tenth of the text")
    ax.set_ylabel("bits per word (bloom)")
legend_on_top(fig, axes[0])
save("3_trend_across_text")


# 4. temperature: lowering it makes base models as flat as instruct ones
b_all = feats[(feats.judge == "bloom") & (feats.model != "human")]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, feat in zip(axes, ["bits_per_word", "local_var"]):
    g = b_all.groupby(["model", "temperature"])[feat]
    mean, sem = g.mean(), g.sem()
    for m in ai:
        temps = [t for t in [0.7, 1.0] if (m, t) in mean.index]
        ax.errorbar(temps, [mean[(m, t)] for t in temps], yerr=[sem[(m, t)] for t in temps],
                    marker="o", ms=8, lw=2, capsize=3, color=COLORS[m], label=m)
    h = bloom[bloom.model == "human"][feat].mean()
    ax.axhline(h, color=COLORS["human"], ls="--", lw=1.5, label="human")
    ax.set_xticks([0.7, 1.0])
    ax.set_xlim(0.6, 1.1)
    ax.set_xlabel("temperature")
    ax.set_title(NICE[feat])
legend_on_top(fig, axes[0])
save("4_temperature")


# 5. internal judge: how surprised is a model by its own text vs the human text
internal = pd.read_csv(f"{A}/internal_judge.csv")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, lang in zip(axes, ["en", "hi"]):
    gens = [m for m in ai if not (m == "llama-it" and lang == "hi")]
    own, human = [], []
    for m in gens:
        rows = internal[(internal.judge == f"internal-{m}") & (internal.lang == lang)]
        o = rows[(rows.model == m) & (rows.temperature == 1.0)].bits_per_word
        h = rows[rows.model == "human"].bits_per_word
        own.append(o.iloc[0] if len(o) else np.nan)
        human.append(h.iloc[0] if len(h) else np.nan)
    grouped(ax, gens, {"its own text": own, "human text": human},
            colors={"its own text": "#e76f51", "human text": "#222222"})
    ax.set_title(f"{LANG[lang]}: each model as its own judge")
    ax.set_ylabel("bits per word")
legend_on_top(fig, axes[0], ncol=2)
save("5_internal_judge")


# 6. classifier: macro f1 per model, and confusion matrix of the pooled logistic one
clf = pd.read_csv(f"{A}/classifier.csv")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1.6, 1]})
labels = list(clf["machine texts"].unique())
series = {c: clf[clf.classifier == c].set_index("machine texts").reindex(labels).macro_f1.values
          for c in ["naive bayes", "logistic", "tf-idf"]}
grouped(axes[0], labels, series, colors=CLF_COLORS)
axes[0].set_ylim(0, 1.15)
axes[0].set_ylabel("macro f1")
axes[0].set_title("human vs machine classifier")
axes[0].tick_params(axis="x", rotation=20)
axes[0].legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
cm = pd.read_csv(f"{A}/confusion_logistic.csv", index_col=0)
share = cm.div(cm.sum(axis=1), axis=0)
axes[1].imshow(share.values, cmap="Blues", vmin=0, vmax=1)
for r in range(2):
    for c in range(2):
        axes[1].text(c, r, f"{cm.values[r, c]}\n({share.values[r, c]:.0%})", ha="center", va="center",
                     color="white" if share.values[r, c] > 0.5 else "black")
axes[1].set_xticks([0, 1])
axes[1].set_xticklabels(["said human", "said machine"])
axes[1].set_yticks([0, 1])
axes[1].set_yticklabels(["human", "machine"])
axes[1].set_title("confusion matrix (logistic, all models)")
save("6_classifier")


# 7. transfer to unseen languages, genres and models
tr = pd.read_csv(f"{A}/transfer.csv")
tests = list(tr.test.unique())
fig, ax = plt.subplots(figsize=(9, 6))
y = np.arange(len(tests))
for i, name in enumerate(["logistic", "tf-idf"]):
    vals = tr[tr.classifier == name].set_index("test").reindex(tests).macro_f1.values
    ax.barh(y + (i - 0.5) * 0.4, vals, 0.4, color=CLF_COLORS[name],
            label="uid features (logistic)" if name == "logistic" else "tf-idf")
ax.set_yticks(y)
ax.set_yticklabels(tests)
ax.invert_yaxis()
ax.axvline(0.5, color="grey", ls="--", lw=1)
ax.set_xlabel("macro f1")
ax.set_title("does the classifier carry over?")
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.4, -0.1))
save("7_transfer")


# 8. the mgpt fix (numbers from the mgpt check in score_human, 8 hindi texts, and the mid report)
agree = pd.read_csv(f"{A}/judge_agreement.csv")
now = agree[(agree.lang == "hi") & (agree.judges == "bloom-mgpt")].spearman.iloc[0]
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
pos = ["0-400", "400-800", "800-1200", "1200+"]
axes[0].plot(pos, [2.49, 5.58, 6.09, 6.25], marker="o", color="#e76f51", label="before (whole text)")
axes[0].plot(pos, [1.69, 1.73, 1.74, 1.85], marker="o", color="#2a9d8f", label="after (512-token windows)")
axes[0].set_xlabel("token position in the continuation")
axes[0].set_ylabel("bits per token")
axes[0].set_title("mgpt on hindi: surprisal by position")
axes[0].legend(frameon=False)
axes[1].bar(["before", "after"], [18.91, 6.50], color=["#e76f51", "#2a9d8f"])
axes[1].set_title("mgpt, hindi bits per word")
axes[2].bar(["mid report", "final"], [0.54, now], color=["#e76f51", "#2a9d8f"])
axes[2].set_ylim(0, 1)
axes[2].set_title("bloom-mgpt agreement on hindi")
save("8_mgpt_fix")

print(f"\ndone, graphs are in {OUT}/")