"""Paths and helpers shared by the other scripts."""
import re
from pathlib import Path

import pandas as pd
import pyhmmer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

TAIR = DATA / "TAIR10_pep_20110103_representative_gene_model"
WITHANIA = DATA / "withania_somnifera_proteins.fa"
SUPPLEMENT = DATA / "weng_paper_supplementary_data.xlsx"
MOORE_S1 = DATA / "moore2019/pnas.1817074116.sd01.xlsx"

AA = "ACDEFGHIKLMNPQRSTVWY"
LABEL_SETS = ["moore", "plus_sterol"]

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)


def read_fasta(path):
    seqs, name, chunks = {}, None, []
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            if name:
                seqs[name] = "".join(chunks)
            name, chunks = line[1:].split()[0], []
        elif line:
            chunks.append(line)
    if name:
        seqs[name] = "".join(chunks)
    return {k: v.rstrip("*").upper() for k, v in seqs.items()}


def write_fasta(path, seqs):
    with open(path, "w") as fh:
        for name, seq in seqs.items():
            fh.write(f">{name}\n{seq}\n")


def gene_of(protein_id):
    return protein_id.split(".")[0]


def save_report(filename, lines):
    text = "\n".join(str(line) for line in lines) + "\n"
    (RESULTS / filename).write_text(text)
    print(text)


_ALPHABET = pyhmmer.easel.Alphabet.amino()


def _decode(x):
    return x.decode() if isinstance(x, bytes) else x


def _digitize(seqs):
    return [pyhmmer.easel.TextSequence(name=k.encode(), sequence=re.sub(f"[^{AA}]", "X", v))
            .digitize(_ALPHABET) for k, v in seqs.items()]


def search(queries, targets, max_evalue=1e-3):
    """phmmer every query against every target. Identity is over the shorter protein."""
    db = pyhmmer.easel.DigitalSequenceBlock(_ALPHABET, _digitize(targets))
    rows = []
    for hits in pyhmmer.hmmer.phmmer(_digitize(queries), db, cpus=0, E=max_evalue):
        query = _decode(hits.query.name)
        for hit in hits:
            target = _decode(hit.name)
            if target == query:
                continue
            matched = sum(c.isalpha() for c in hit.best_domain.alignment.identity_sequence)
            shorter = min(len(queries[query]), len(targets[target]))
            rows.append((query, target, hit.evalue, round(hit.score, 1), round(matched / shorter, 3)))
    return pd.DataFrame(rows, columns=["query", "target", "evalue", "bitscore", "identity"])
