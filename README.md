# withanolide-classifier

Does a specialized-metabolism enzyme classifier trained on Arabidopsis work on a pathway from a different plant?

- **Train:** 2,622 Arabidopsis enzymes labeled specialized (SM) or general (GM) metabolism, from Moore et al. 2019.
- **Test:** 45 ashwagandha proteins. 29 from the withanolide gene cluster, 16 sterol-pathway orthologs.
- **Answer:** partly. The models find the CYP88 enzymes but miss 24ISO, the first committed step.

## Background

- Plants run two kinds of metabolism. General metabolism (GM) is what every plant needs. Specialized metabolism (SM) makes defense compounds and most plant-derived drugs.
- Moore et al. 2019 trained a classifier to tell GM and SM enzymes apart in Arabidopsis.
- Withanolides are the medicinal steroids in ashwagandha. Reynolds et al. 2026 found the gene cluster that makes them.
- Withanolides are built from sterols, so their enzymes look like GM sterol enzymes. That makes them a hard test case.

## Results

| Model | Arabidopsis CV, unseen families | Ashwagandha test, AuROC [95% CI] |
|---|---|---|
| Nearest neighbor | 0.58 | 0.85 [0.73-0.96] |
| Logistic regression | 0.60 | 0.71 [0.55-0.85] |
| Neural network | 0.65 | 0.80 [0.65-0.92] |

- The models score the CYP88 enzymes as SM.
- They score 24ISO, CYP749B2 and SDH2 as GM.
- 24ISO is the first committed step, so a genome-wide SM screen would probably miss where this pathway starts.

## Limitations

- The test set is 45 proteins, and only 11 are enzymes shown to be active. The numbers are descriptive, not statistical.
- Random splits inflate scores. Nearest neighbor gets 0.94 on a random split and 0.58 on unseen families. Every split here is homology-aware.
- The neural network can move one protein's score by up to 0.48 between random seeds, so scores are averaged over 5 seeds.
- Features are sequence composition only. ESM-2 embeddings are coded in `src/embeddings.py` but have not been run.

## Install

```
pip install -r requirements.txt
```

Python 3.10 or newer. `torch` and `transformers` are only needed for `embeddings.py`.

## Usage

Run from `src/`, in this order.

| Script | What it does | Time |
|---|---|---|
| `arabidopsis_data.py` | Training set from Moore labels and TAIR10 | seconds |
| `withania_data.py` | Ashwagandha test set | 30s |
| `features.py` | Label sets and sequence features | seconds |
| `embeddings.py` | ESM-2 embeddings, optional, downloads a model | varies |
| `homology.py` | Homology-aware folds | 8 min |
| `crossvalidate.py` | Baselines and models | 90s |
| `predict.py` | Scores the test set, draws figures | 80s |

- Every script writes a `report_*.txt` into `results/`.
- `embeddings.py` is optional. The other scripts pick the embeddings up on their own once the file exists.

## Layout

```
data/      input files
results/   output tables and reports
figures/   plots
src/       scripts
notes/     working notes on each part
```

## Data

| File | What | Source |
|---|---|---|
| `data/TAIR10_pep_20110103_representative_gene_model` | Arabidopsis proteins, one per gene | TAIR10, via [Sol Genomics](https://solgenomics.net/ftp/genomes/Arabidopsis_thaliana/annotation/TAIR10) |
| `data/withania_somnifera_proteins.fa` | Ashwagandha proteins | [Zenodo 10.5281/zenodo.17932505](https://zenodo.org/records/17932505), CC BY 4.0 |
| `data/weng_paper_supplementary_data.xlsx` | Cloning primers | [Reynolds et al. 2026](https://www.nature.com/articles/s41477-026-02220-z), supplementary |
| `data/moore2019/pnas.1817074116.sd01.xlsx` | SM/GM labels | [Moore et al. 2019](https://doi.org/10.1073/pnas.1817074116), Dataset S1 |
| `data/moore2019/pnas.1817074116.sd03.xlsx` | Published model performance | same |

Cluster gene IDs come from the authors' analysis code ([erinreynolds/withania_somnifera](https://github.com/erinreynolds/withania_somnifera), `20231016_desq2.R`, commit `45b8999`). To find which gene copy was cloned, the primers in the supplementary table are translated and matched to protein ends.

## Methods

**Two label sets**

- `labels_moore.csv` uses the published labels.
- `labels_plus_sterol.csv` adds 11 core sterol genes as GM. Moore left them unlabeled.
- The ashwagandha GM proteins are orthologs of those same 11 genes, so the second set makes the test easier. Both are reported. Use `moore` for the real answer.

**Homology-aware splits**

- Similar proteins are grouped, and each group stays inside one fold.
- Two cutoffs: 40% identity, and any clear homology.
- Under the strict cutoff all 140 labeled P450s land in one cluster, so the model cannot use P450s to predict P450s.

**Novelty control**

- Unfamiliarity is 1 minus identity to the closest training protein.
- On `moore` it scores 0.49, a coin flip. The models are not just flagging unfamiliar proteins.
- On `plus_sterol` it scores 0.94, which measures the bias that label set adds.

## Acknowledgments

Code was developed with help from AI coding tools.

## References

- Moore BM, et al. Robust predictions of specialized metabolism genes through machine learning. *PNAS* 2019. https://doi.org/10.1073/pnas.1817074116
- Reynolds E, et al. Elucidation of gene clusters underlying withanolide biosynthesis in ashwagandha. *Nature Plants* 2026. https://www.nature.com/articles/s41477-026-02220-z
- Lin Z, et al. Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science* 2023. https://doi.org/10.1126/science.ade2574
