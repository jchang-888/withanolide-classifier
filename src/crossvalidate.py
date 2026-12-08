"""Cross-validate baselines and models on Arabidopsis, under three kinds of split."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import LABEL_SETS, RESULTS, save_report
from models import load_features, logreg, mlp

SEED = 0
features = load_features()
folds = pd.read_csv(RESULTS / "folds.csv").set_index("gene")
hits = pd.read_csv(RESULTS / "train_vs_train_hits.csv.gz")


def family_prior(train, test):
    """Fraction of SM among training genes in the same Moore family group."""
    return test.family.map(train.groupby("family").y.mean()).fillna(train.y.mean()).values


def nearest_neighbour(train, test, k=5):
    """Bitscore-weighted SM fraction of the k most similar training proteins."""
    h = hits[hits["query"].isin(test.index) & hits.target.isin(set(train.index))].copy()
    h["y"] = h.target.map(train.y)
    h = h.sort_values("bitscore", ascending=False).groupby("query").head(k)
    score = h.groupby("query").apply(lambda d: np.average(d.y, weights=d.bitscore),
                                     include_groups=False)
    return test.index.map(score).fillna(train.y.mean()).values


predictions = []
for label_set in LABEL_SETS:
    labels = pd.read_csv(RESULTS / f"labels_{label_set}.csv").set_index("gene")
    labels["y"] = (labels.label == "SM").astype(int)
    labels["family"] = labels.family.fillna("none")

    splits = {"random": pd.Series(0, index=labels.index)}
    for k, (_, held_out) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED)
                                      .split(labels, labels.y)):
        splits["random"].iloc[held_out] = k
    for name in ["id40", "family"]:
        splits[name] = folds.loc[labels.index, f"fold_{name}"]

    for split, assignment in splits.items():
        for k in range(5):
            train, test = labels[assignment != k], labels[assignment == k]
            scores = {"majority": np.zeros(len(test)),
                      "family_prior": family_prior(train, test),
                      "nearest_neighbour": nearest_neighbour(train, test)}
            for fset, X in features.items():
                train_X, test_X = X.loc[train.index].values, X.loc[test.index].values
                scores[f"logreg_{fset}"] = logreg(train_X, train.y.values, test_X)
                scores[f"mlp_{fset}"] = mlp(train_X, train.y.values, test_X)
            for method, score in scores.items():
                predictions.append(pd.DataFrame(
                    {"label_set": label_set, "split": split, "fold": k, "method": method,
                     "gene": test.index, "y": test.y.values, "family": test.family.values,
                     "score": score}))
        print(f"done: {label_set}, {split} split")

predictions = pd.concat(predictions, ignore_index=True)
predictions.to_csv(RESULTS / "cv_predictions.csv.gz", index=False)


def auroc(y, score):
    return round(roc_auc_score(y, score), 3) if len(set(y)) == 2 else np.nan


metrics = pd.DataFrame([
    {"label_set": label_set, "split": split, "method": method,
     "auroc": auroc(d.y, d.score),
     "auprc": round(average_precision_score(d.y, d.score), 3),
     "auroc_p450": auroc(*[d[d.family == "p450"][c] for c in ("y", "score")]),
     "n": len(d), "n_SM": int(d.y.sum())}
    for (label_set, split, method), d in
    predictions.groupby(["label_set", "split", "method"])])
metrics.to_csv(RESULTS / "cv_metrics.csv", index=False)

order = ["majority", "family_prior", "nearest_neighbour"] + \
        [f"{m}_{f}" for f in features for m in ("logreg", "mlp")]
report = ["Held-out metrics, AuROC / AuPRC / AuROC within P450s", ""]
for label_set in LABEL_SETS:
    table = metrics[metrics.label_set == label_set].copy()
    table["cell"] = table[["auroc", "auprc", "auroc_p450"]].astype(str).agg(" / ".join, axis=1)
    report += [f"Label set: {label_set}",
               table.pivot(index="method", columns="split", values="cell")
                    .reindex(order)[["random", "id40", "family"]].to_string(), ""]
save_report("report_crossvalidate.txt", report)
