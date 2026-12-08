"""Train on all of Arabidopsis, score the ashwagandha proteins, draw the figures."""
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import FIGURES, LABEL_SETS, RESULTS, save_report
from models import load_features, logreg, mlp

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GROUPS = ["tested SM", "cluster SM", "sterol GM"]
COLOURS = {"tested SM": "#2a78d6", "cluster SM": "#1baf7a", "sterol GM": "#eb6834"}
MLP_SEEDS = 5
BOOTSTRAPS = 2000

features = load_features()
descriptions = pd.read_csv(RESULTS / "train_labels.csv").set_index("gene").description
hits = pd.read_csv(RESULTS / "test_vs_train_hits.csv")

test = pd.read_csv(RESULTS / "test_labels.csv").set_index("protein")
test["y"] = (test.label == "SM").astype(int)
test["group"] = np.where(test.label == "GM", "sterol GM",
                         np.where(test.tier.str.startswith("cloned, enzyme"),
                                  "tested SM", "cluster SM"))

rows = []
for label_set in LABEL_SETS:
    labels = pd.read_csv(RESULTS / f"labels_{label_set}.csv").set_index("gene")
    labels["y"] = (labels.label == "SM").astype(int)

    h = hits[hits.target.isin(labels.index)].copy()
    h["y"] = h.target.map(labels.y)
    h = h.sort_values(["bitscore", "target"], ascending=[False, True])
    closest = h.drop_duplicates("query").set_index("query")
    neighbours = h.groupby("query").head(5).groupby("query").apply(
        lambda d: np.average(d.y, weights=d.bitscore), include_groups=False)

    scores = {"nearest_neighbour": test.index.map(neighbours).fillna(labels.y.mean()).values,
              # If this alone separates SM from GM, the models may be scoring novelty,
              # not specialisation.
              "unfamiliarity": 1 - test.index.map(closest.identity).fillna(0).values}
    for fset, X in features.items():
        train_X, test_X = X.loc[labels.index].values, X.loc[test.index].values
        scores[f"logreg_{fset}"] = logreg(train_X, labels.y.values, test_X)
        runs = [mlp(train_X, labels.y.values, test_X, seed=s) for s in range(MLP_SEEDS)]
        scores[f"mlp_{fset}"] = np.mean(runs, axis=0)
        scores[f"mlp_{fset}_seed_sd"] = np.std(runs, axis=0)

    for method, score in scores.items():
        row = test[["gene", "name", "group", "y"]].copy()
        row["label_set"], row["method"], row["score"] = label_set, method, score
        row["closest_arabidopsis"] = test.index.map(closest.target)
        row["closest_identity"] = test.index.map(closest.identity)
        row["closest_label"] = row.closest_arabidopsis.map(labels.label)
        row["closest_description"] = row.closest_arabidopsis.map(descriptions) \
                                        .fillna(row.closest_arabidopsis.map(labels.source))
        rows.append(row.reset_index())

scored = pd.concat(rows, ignore_index=True)
scored.to_csv(RESULTS / "test_scores.csv", index=False)

rng = np.random.default_rng(0)


def auroc_ci(y, score):
    """Bootstrap interval. Only 45 proteins, so it is wide and approximate."""
    y, score = np.asarray(y), np.asarray(score)
    draws = [roc_auc_score(y[i], score[i]) for i in
             (rng.integers(0, len(y), len(y)) for _ in range(BOOTSTRAPS))
             if len(set(y[i])) == 2]
    low, high = np.percentile(draws, [2.5, 97.5])
    return round(roc_auc_score(y, score), 3), round(low, 3), round(high, 3)


metrics = []
for (label_set, method), d in scored[~scored.method.str.endswith("_seed_sd")] \
        .groupby(["label_set", "method"]):
    for comparison, subset in [("all SM vs GM", d),
                               ("tested SM vs GM", d[d.group != "cluster SM"])]:
        estimate, low, high = auroc_ci(subset.y, subset.score)
        metrics.append({"label_set": label_set, "method": method, "comparison": comparison,
                        "auroc": estimate, "ci_low": low, "ci_high": high,
                        "n_SM": int(subset.y.sum()), "n_GM": int((1 - subset.y).sum()),
                        "frac_SM_over_half": round((subset[subset.y == 1].score > 0.5).mean(), 2),
                        "frac_GM_over_half": round((subset[subset.y == 0].score > 0.5).mean(), 2)})
metrics = pd.DataFrame(metrics)
metrics.to_csv(RESULTS / "test_metrics.csv", index=False)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


shown = ["nearest_neighbour", "logreg_seqcomp", "mlp_seqcomp"] + \
        (["mlp_esm2"] if "esm2" in features else [])
fig, axes = plt.subplots(2, len(shown), figsize=(3.2 * len(shown), 6.4), sharey=True)
for row, label_set in enumerate(LABEL_SETS):
    for col, method in enumerate(shown):
        ax = axes[row, col]
        d = scored[(scored.label_set == label_set) & (scored.method == method)]
        for i, group in enumerate(GROUPS):
            values = d[d.group == group].score.values
            jitter = np.random.default_rng(i).uniform(-0.18, 0.18, len(values))
            ax.scatter(i + jitter, values, s=36, color=COLOURS[group],
                       edgecolor="#fcfcfb", linewidth=1.5, zorder=3)
            ax.plot([i - 0.28, i + 0.28], [np.median(values)] * 2, color="#0b0b0b", lw=2, zorder=4)
        ax.axhline(0.5, color="#c3c2b7", lw=1, ls="--", zorder=1)
        ax.set_xticks(range(3), [g.replace(" ", "\n") for g in GROUPS], fontsize=9, color="#52514e")
        ax.set_ylim(-0.03, 1.03)
        m = metrics[(metrics.label_set == label_set) & (metrics.method == method)
                    & (metrics.comparison == "all SM vs GM")].iloc[0]
        ax.set_title(f"{method} ({label_set})\nAuROC {m.auroc} [{m.ci_low}-{m.ci_high}]", fontsize=9)
        style(ax)
        if col == 0:
            ax.set_ylabel("predicted SM score", color="#52514e")
fig.suptitle("Ashwagandha proteins scored by Arabidopsis-trained models (line = median)", fontsize=11)
fig.tight_layout()
fig.savefig(FIGURES / "scores_by_group.png", dpi=200, facecolor="#fcfcfb")

fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for ax, label_set in zip(axes, LABEL_SETS):
    d = scored[(scored.label_set == label_set) & (scored.method == "mlp_seqcomp")]
    for group in GROUPS:
        g = d[d.group == group]
        ax.scatter(g.closest_identity * 100, g.score, s=36, color=COLOURS[group], label=group,
                   edgecolor="#fcfcfb", linewidth=1.5)
    ax.set_xlabel("identity to closest Arabidopsis training protein (%)", color="#52514e")
    ax.set_title(f"mlp_seqcomp ({label_set})", fontsize=10)
    style(ax)
axes[0].set_ylabel("predicted SM score", color="#52514e")
axes[0].legend(frameon=False, fontsize=9)
fig.suptitle("Do the scores just track how unfamiliar a protein is?", fontsize=11)
fig.tight_layout()
fig.savefig(FIGURES / "scores_vs_identity.png", dpi=200, facecolor="#fcfcfb")

report = ["AuROC on the ashwagandha test set, with 95% bootstrap interval", ""]
for comparison in ["all SM vs GM", "tested SM vs GM"]:
    table = metrics[metrics.comparison == comparison].copy()
    table["cell"] = (table.auroc.astype(str) + " [" + table.ci_low.astype(str)
                     + "-" + table.ci_high.astype(str) + "]")
    report += [comparison,
               table.pivot(index="method", columns="label_set", values="cell").to_string(), ""]

per_protein = scored[scored.method == "mlp_seqcomp"].pivot_table(
    index=["protein", "name", "group"], columns="label_set", values="score")
per_protein["difference"] = per_protein.plus_sterol - per_protein.moore
moore_mlp = scored[(scored.label_set == "moore") & (scored.method == "mlp_seqcomp")]
report += ["mlp_seqcomp score per protein:",
           per_protein.round(2).sort_values("difference").to_string(), "",
           f"Spearman correlation between score and closest identity (moore): "
           f"{moore_mlp.score.corr(moore_mlp.closest_identity, method='spearman'):.2f}"]
save_report("report_predict.txt", report)
