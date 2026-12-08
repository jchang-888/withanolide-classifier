"""Cross-validation folds that keep related proteins together, so scores are not inflated."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import RESULTS, read_fasta, save_report, search

SPLITS = {"id40": lambda h: h.identity >= 0.40,      # close relatives
          "family": lambda h: h.evalue < 1e-10}      # any clear homology, a stricter split

labels = pd.read_csv(RESULTS / "labels_plus_sterol.csv")  # superset of the moore set
test = pd.read_csv(RESULTS / "test_labels.csv")
seqs = read_fasta(RESULTS / "all_proteins.fa")

train_seqs = {gene: seqs[gene] for gene in labels.gene}
train_hits = search(train_seqs, train_seqs)
train_hits.to_csv(RESULTS / "train_vs_train_hits.csv.gz", index=False)

test_hits = search({p: seqs[p] for p in test.protein}, train_seqs)
test_hits.to_csv(RESULTS / "test_vs_train_hits.csv", index=False)


def connected_components(ids, edges):
    """Union-find: anything linked by at least one edge ends up in the same group."""
    parent = {i: i for i in ids}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        parent[root(a)] = root(b)
    numbering = {r: n for n, r in enumerate(sorted({root(i) for i in ids}))}
    return {i: numbering[root(i)] for i in ids}


folds = labels[["gene", "label"]].copy()
report = [f"Training proteins: {len(train_seqs)}",
          f"train-vs-train hits: {len(train_hits)}, test-vs-train hits: {len(test_hits)}"]

for name, rule in SPLITS.items():
    edges = train_hits.loc[rule(train_hits), ["query", "target"]].itertuples(index=False)
    folds[f"cluster_{name}"] = folds.gene.map(connected_components(list(train_seqs), edges))
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    assignment = np.zeros(len(folds), dtype=int)
    for k, (_, held_out) in enumerate(splitter.split(folds, folds.label, folds[f"cluster_{name}"])):
        assignment[held_out] = k
    folds[f"fold_{name}"] = assignment

    sizes = folds[f"cluster_{name}"].value_counts()
    per_fold = folds.groupby(f"fold_{name}").label.value_counts().unstack().fillna(0).astype(int)
    report += [f"\n[{name}] clusters: {len(sizes)}, singletons: {(sizes == 1).sum()}, "
               f"largest: {sizes.iloc[0]}, top 5: {sizes.head().tolist()}",
               f"[{name}] per fold:\n{per_fold.to_string()}"]

folds.to_csv(RESULTS / "folds.csv", index=False)

closest = test_hits.sort_values(["bitscore", "target"], ascending=[False, True]) \
                   .drop_duplicates("query").set_index("query")
test["closest_identity"] = test.protein.map(closest.identity)
report += [f"\nMedian identity to the closest training protein, by label: "
           f"{test.groupby('label').closest_identity.median().round(3).to_dict()}",
           f"Test proteins with no training hit: {test.closest_identity.isna().sum()}"]
save_report("report_homology.txt", report)
