"""Ashwagandha test set: withanolide cluster enzymes (SM) vs sterol orthologs (GM)."""
import re

import pandas as pd
from Bio.Seq import Seq

from common import (RESULTS, SUPPLEMENT, TAIR, WITHANIA, gene_of, read_fasta,
                    save_report, search, write_fasta)

# Cluster gene names from the authors' code: github.com/erinreynolds/withania_somnifera,
# 20231016_desq2.R, commit 45b8999.
CLUSTER = {
    "g3303": "CYP87G1_1", "g3304": "24ISO_1", "g3305": "SULF_2", "g3306": "CYP749B2_1",
    "FUN_112423": "CYP88C10_1", "g3307": "SDH_1", "g3308": "AT_1", "g3309": "ALP1-like",
    "g3310": "CYP88C7_1", "g3311": "CYP88C10_2", "g3312b": "CYP87G1_2", "g3312": "CYP87G1_3",
    "g3313": "24ISO_2", "g3314": "SDH_2", "g3315": "CYP88C7_2", "g3316_g3317": "psuedo_CYP749B2",
    "g3318": "AT_2", "g3319": "zinc-finger-like", "g3320": "SULF_1",
    "g18181": "CYP749B2_5", "g18182": "OGD7", "g18183": "CYP749B2_4", "g18184": "CYP749B2_3",
    "g18185": "CYP88C8_2", "g18186": "pseudo_CYP749B2", "g18187": "OGD6", "g18188": "OGD5",
    "g18189": "OGD4", "g18190": "pseudo_OGD", "g18191": "CYP88C7_3", "g18192": "CYP88C8_1",
    "g18193": "OGD3", "g18194": "OGD2", "g18195": "OGD1", "g18196": "pseudo_24ISO",
    "g18197": "psuedo_CYP87G1",
}

# Enzymes Reynolds et al. 2026 report as working pathway steps.
ACTIVE = {"CYP87G1", "CYP749B2", "CYP88C7", "CYP88C10", "SDH2", "SULF1", "24ISO"}

# Arabidopsis sterol and brassinosteroid genes, used to find GM orthologs.
STEROL = {
    "AT5G13710": "SMT1", "AT1G20330": "SMT2", "AT4G12110": "SMO1-1", "AT1G07420": "SMO2-1",
    "AT1G11680": "CYP51G1", "AT1G20050": "HYD1", "AT3G02580": "DWF7", "AT1G50430": "DWF5",
    "AT3G19820": "DWF1", "AT2G34500": "CYP710A1", "AT3G50660": "DWF4/CYP90B1",
    "AT5G05690": "CPD/CYP90A1", "AT3G13730": "CYP90D1", "AT5G38970": "BR6OX1/CYP85A1",
    "AT3G30180": "BR6OX2/CYP85A2", "AT4G36380": "ROT3/CYP90C1", "AT2G07050": "CAS1",
}

withania = read_fasta(WITHANIA)
tair = read_fasta(TAIR)


# --- which gene copy was actually cloned, from the paper's primers ------------
def primer_peptide(sequence, direction):
    """Translate a primer's gene-specific 3' end into the peptide it encodes."""
    tail = re.search(r"[ACGT]{15,}$", sequence)
    if not tail:
        return None
    dna = tail.group(0)
    if direction == "fwd":
        if "ATG" not in dna:
            return None
        dna = dna[dna.find("ATG"):]
        peptide = str(Seq(dna[:len(dna) // 3 * 3]).translate())
    else:
        dna = str(Seq(dna).reverse_complement())
        peptide = str(Seq(dna[len(dna) % 3:]).translate()).removesuffix("*")
    # An internal stop means the reading frame is wrong, so the match is not usable.
    return peptide if "*" not in peptide and len(peptide) >= 5 else None


rows = []
for _, primer in pd.read_excel(SUPPLEMENT, sheet_name="primers").iterrows():
    name = str(primer["Name"])
    if not re.search(r"CYP|SULF|SDH|24_iso", name, re.I) or "qpcr" in name.lower():
        continue
    direction = "fwd" if "fwd" in name.lower() else "rev" if "rev" in name.lower() else None
    peptide = primer_peptide(str(primer["Sequence"]).strip(), direction) if direction else None
    if not peptide:
        continue
    match = str.startswith if direction == "fwd" else str.endswith
    genes = sorted({gene_of(k) for k, seq in withania.items() if match(seq, peptide)})
    rows.append({"primer": primer["Code"], "name": name,
                 "end": "N-term" if direction == "fwd" else "C-term", "peptide": peptide,
                 "matching_genes": ";".join(genes), "description": primer["Description"]})

primers = pd.DataFrame(rows)
primers.to_csv(RESULTS / "primer_matches.csv", index=False)


def cloned_copies(enzyme):
    """Genes hit by both a forward and a reverse primer for this enzyme."""
    sub = primers[primers.name.str.upper().str.replace("-", "_").str.startswith(enzyme.upper())]
    ends = {end: [set(x.split(";")) for x in sub[sub.end == end].matching_genes if x]
            for end in ("N-term", "C-term")}
    return {g for f in ends["N-term"] for r in ends["C-term"] for g in f & r}


cloned = {e: cloned_copies(e) for e in
          ["CYP87G1", "CYP749B2", "CYP88C7", "CYP88C10", "SDH1", "SDH2", "SULF1"]}
cloned["24ISO"] = {"g3313"} if "g3313" in primers[
    primers.name.str.startswith("24_iso")].matching_genes.str.cat(sep=";") else set()


def tier_of(gene, label, cloned_as):
    if "pseudo" in label.lower() or "psuedo" in label.lower():
        return "pseudogene (excluded)"
    if label in ("ALP1-like", "zinc-finger-like"):
        return "not an enzyme (excluded)"
    if cloned_as and cloned_as[0] in ACTIVE:
        return "cloned, enzyme reported active"
    return "cloned, activity not confirmed here" if cloned_as else "cluster, not cloned"


cluster = pd.DataFrame([
    {"gene": gene, "script_label": label, "enzyme": re.sub(r"[_-]\d+$", "", label),
     "cloned_as": ";".join(c := [e for e, g in cloned.items() if gene in g]),
     "tier": tier_of(gene, label, c),
     "protein_ids": ";".join(p := sorted(k for k in withania if gene_of(k) == gene)),
     "in_fasta": bool(p)}
    for gene, label in CLUSTER.items()])
cluster.to_csv(RESULTS / "cluster_genes.csv", index=False)


# --- GM negatives: reciprocal best hits of Arabidopsis sterol genes -----------
queries = {gene + ".1": tair[gene + ".1"] for gene in STEROL}
forward = search(queries, withania)
forward = forward[~forward.target.map(gene_of).isin(CLUSTER)]
# Some genes have identical duplicate copies, so break score ties by name to stay reproducible.
best = lambda df: df.sort_values(["bitscore", "target"], ascending=[False, True]).drop_duplicates("query")
forward = best(forward)

back = best(search({t: withania[t] for t in forward.target}, tair)).set_index("query")

orthologs = pd.DataFrame([
    {"arabidopsis_gene": (agi := gene_of(r["query"])), "name": STEROL[agi],
     "withania_protein": r.target, "withania_gene": gene_of(r.target),
     "evalue": r.evalue, "bitscore": r.bitscore,
     "back_hit": (b := gene_of(back.target.get(r.target, ""))), "reciprocal": b == agi}
    for _, r in forward.iterrows()])
orthologs.to_csv(RESULTS / "sterol_orthologs.csv", index=False)


# --- final test set -----------------------------------------------------------
keep = cluster[~cluster.tier.str.contains("excluded")]
test = pd.DataFrame(
    [{"protein": r.protein_ids.split(";")[0], "gene": r.gene, "label": "SM",
      "name": r.cloned_as or r.enzyme, "tier": r.tier} for _, r in keep.iterrows()]
    + [{"protein": r.withania_protein, "gene": r.withania_gene, "label": "GM",
        "name": r["name"] + " ortholog", "tier": "reciprocal best hit"}
       for _, r in orthologs[orthologs.reciprocal].drop_duplicates("withania_gene").iterrows()])
test["length"] = test.protein.map(lambda p: len(withania[p]))
test.to_csv(RESULTS / "test_labels.csv", index=False)
write_fasta(RESULTS / "test_proteins.fa", {p: withania[p] for p in test.protein})

save_report("report_withania_data.txt", [
    f"Withania proteins: {len(withania)} ({len({gene_of(k) for k in withania})} genes)",
    f"Cluster genes: {len(cluster)}, found in FASTA: {cluster.in_fasta.sum()}",
    f"Tiers: {cluster.tier.value_counts().to_dict()}",
    f"Cloned copies from primers: {({k: sorted(v) for k, v in cloned.items()})}",
    f"Sterol queries: {len(orthologs)}, reciprocal best hits: {orthologs.reciprocal.sum()}",
    f"Dropped (not reciprocal): "
    f"{orthologs[~orthologs.reciprocal][['name', 'withania_gene', 'back_hit']].values.tolist()}",
    f"Test set: {test.label.value_counts().to_dict()}",
    f"Sterol orthologs tied with an identical duplicate copy: "
    f"{sorted(orthologs[orthologs.reciprocal].name[orthologs.withania_protein.map(lambda p: sum(s == withania[p] for s in withania.values())) > 1])}",
])
