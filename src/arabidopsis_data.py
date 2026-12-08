"""Arabidopsis training set: Moore et al. 2019 SM/GM labels joined to TAIR10 proteins."""
import pandas as pd

from common import MOORE_S1, RESULTS, TAIR, read_fasta, save_report, write_fasta

COLUMNS = {
    "TAIR gene name": "gene",
    "TAIR short desc.": "description",
    "Instances defined as": "label",                              # GO and AraCyc combined
    "Instances (with evidence code) defined as": "label_strict",  # experimental evidence only
    "Targeted families": "family",
    "Mean SM score": "moore_sm_score",
}

s1 = pd.read_excel(MOORE_S1, sheet_name="Sheet 1", header=1).rename(columns=COLUMNS)
s1 = s1.dropna(subset=["gene"])
s1["gene"] = s1["gene"].str.upper().str.strip()

proteins = {gene.split(".")[0].upper(): seq for gene, seq in read_fasta(TAIR).items()}

labeled = s1[s1.label.isin(["SM", "GM"])].copy()
missing = sorted(set(labeled.gene) - set(proteins))
labeled = labeled[labeled.gene.isin(proteins)]
labeled["length"] = labeled.gene.map(lambda g: len(proteins[g]))

labeled[list(COLUMNS.values()) + ["length"]].to_csv(RESULTS / "train_labels.csv", index=False)
write_fasta(RESULTS / "train_proteins.fa", {g: proteins[g] for g in labeled.gene})

save_report("report_arabidopsis_data.txt", [
    f"Moore S1 rows: {len(s1)}",
    f"TAIR10 proteins: {len(proteins)}",
    f"Labels in S1: {s1.label.value_counts(dropna=False).to_dict()}",
    f"Labeled genes with no TAIR10 sequence: {len(missing)} {missing}",
    f"Training set: {labeled.label.value_counts().to_dict()}",
    f"Strict labels within it: {labeled.label_strict.value_counts(dropna=False).to_dict()}",
    f"P450s by label: {labeled[labeled.family == 'p450'].label.value_counts().to_dict()}",
    f"Median length SM / GM: {labeled[labeled.label == 'SM'].length.median()} / "
    f"{labeled[labeled.label == 'GM'].length.median()}",
])
