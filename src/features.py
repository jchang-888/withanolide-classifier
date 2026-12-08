"""Two label sets and the sequence features used to train on them."""
from itertools import product

import numpy as np
import pandas as pd

from common import AA, RESULTS, TAIR, read_fasta, save_report, write_fasta

# Core sterol genes Moore left unlabeled. Adding them as GM gives the model examples
# of sterol enzymes it otherwise never sees, but the ashwagandha negatives are their
# orthologs, so this label set makes the test easier on purpose. Run both.
STEROL_GM = {
    "AT5G13710": "SMT1", "AT1G20330": "SMT2", "AT4G12110": "SMO1-1", "AT1G07420": "SMO2-1",
    "AT1G11680": "CYP51G1", "AT1G20050": "HYD1", "AT3G02580": "DWF7", "AT1G50430": "DWF5",
    "AT3G19820": "DWF1", "AT2G34500": "CYP710A1", "AT2G07050": "CAS1",
}

train = pd.read_csv(RESULTS / "train_labels.csv")
test = pd.read_csv(RESULTS / "test_labels.csv")
tair = {gene.split(".")[0]: seq for gene, seq in read_fasta(TAIR).items()}

assert not set(train.gene) & set(STEROL_GM), "sterol gene already labeled by Moore"

moore = train[["gene", "label", "family"]].assign(source="Moore S1")
added = pd.DataFrame({
    "gene": list(STEROL_GM), "label": "GM",
    "family": ["p450" if n.startswith("CYP") else "none" for n in STEROL_GM.values()],
    "source": [f"added: {n} (core sterol pathway)" for n in STEROL_GM.values()],
})
plus_sterol = pd.concat([moore, added], ignore_index=True)
moore.to_csv(RESULTS / "labels_moore.csv", index=False)
plus_sterol.to_csv(RESULTS / "labels_plus_sterol.csv", index=False)

seqs = {gene: tair[gene] for gene in plus_sterol.gene}
seqs.update(read_fasta(RESULTS / "test_proteins.fa"))
write_fasta(RESULTS / "all_proteins.fa", seqs)

# Kyte & Doolittle 1982 hydrophobicity scale
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5,
          L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
PAIRS = ["".join(p) for p in product(AA, AA)]
PAIR_INDEX = {pair: i for i, pair in enumerate(PAIRS)}
PHYSCHEM = ["log_length", "mean_hydrophobicity", "net_charge_per_res",
            "aromatic_frac", "tiny_frac", "proline_frac"]


def composition(seq):
    return np.array([seq.count(a) / len(seq) for a in AA])


def dipeptides(seq):
    counts = np.zeros(len(PAIRS))
    for i in range(len(seq) - 1):
        counts[PAIR_INDEX[seq[i:i + 2]]] += 1
    return counts / max(len(seq) - 1, 1)


def physchem(seq):
    n = len(seq)
    return np.array([
        np.log10(n),
        np.mean([KD[c] for c in seq]),
        (seq.count("K") + seq.count("R") - seq.count("D") - seq.count("E")) / n,
        sum(seq.count(c) for c in "FWY") / n,
        sum(seq.count(c) for c in "AGS") / n,
        seq.count("P") / n,
    ])


ids = list(seqs)
clean = {i: "".join(c for c in seqs[i] if c in AA) for i in ids}
for name, fn, columns in [("aac", composition, list(AA)),
                          ("dpc", dipeptides, PAIRS),
                          ("physchem", physchem, PHYSCHEM)]:
    X = np.vstack([fn(clean[i]) for i in ids])
    np.savez_compressed(RESULTS / f"features_{name}.npz",
                        ids=np.array(ids), X=X, columns=np.array(columns))

save_report("report_features.txt", [
    f"Label set 'moore': {moore.label.value_counts().to_dict()}",
    f"Label set 'plus_sterol': {plus_sterol.label.value_counts().to_dict()} "
    f"(added {len(added)} sterol genes as GM)",
    f"Proteins with features: {len(ids)} (train {len(plus_sterol)} + test {len(test)})",
    f"Proteins containing non-standard letters: "
    f"{sum(len(clean[i]) != len(seqs[i]) for i in ids)}",
    f"Feature sizes: aac {len(AA)}, dpc {len(PAIRS)}, physchem {len(PHYSCHEM)}",
])
