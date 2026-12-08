# Can an Arabidopsis-trained model recognise withanolide enzymes?

Enzymes split into general metabolism (GM), which every plant needs, and specialized
metabolism (SM), which makes defence compounds and most plant-derived medicines.
Moore et al. 2019 built a classifier that tells the two apart in Arabidopsis.

This repo asks whether that idea transfers to a pathway it never saw: the withanolide
enzymes of ashwagandha (*Withania somnifera*), recently characterised by Reynolds et al. 2026.
Withanolides are built from sterols, so their enzymes look like general-metabolism relatives.
The test is whether a model can see past that.

## Result

Models trained on Arabidopsis flag the CYP88 enzymes as specialized but score 24ISO
(the first committed step), CYP749B2 and SDH2 as general metabolism. A genome-wide SM
predictor would probably miss the start of this pathway.

| | Arabidopsis cross-validation, unseen families | Ashwagandha test, AuROC [95% CI] |
|---|---|---|
| Nearest neighbour | 0.58 | 0.85 [0.73-0.96] |
| Logistic regression | 0.60 | 0.71 [0.55-0.85] |
| Neural network | 0.65 | 0.80 [0.65-0.92] |

Caveats worth reading before believing any of it:

- The test set is 45 proteins, 11 of them enzymes shown to be active. Results are descriptive, not statistical.
- Random train/test splits inflate scores badly (nearest neighbour 0.94 random vs 0.58 on unseen families), which is why every split here is homology-aware.
- The neural network moves by up to 0.48 on a single protein between random seeds, so scores are averaged over 5 seeds.
- Sequence composition is a weak feature set. ESM-2 embeddings are set up in `src/embeddings.py` but have not been run.

## Data

| File | What | Source |
|---|---|---|
| `data/TAIR10_pep_20110103_representative_gene_model` | Arabidopsis proteins, one per gene | TAIR10, via [Sol Genomics](https://solgenomics.net/ftp/genomes/Arabidopsis_thaliana/annotation/TAIR10) |
| `data/withania_somnifera_proteins.fa` | Ashwagandha proteins | [Zenodo 10.5281/zenodo.17932505](https://zenodo.org/records/17932505), CC BY 4.0 |
| `data/weng_paper_supplementary_data.xlsx` | Cloning primers | [Reynolds et al. 2026](https://www.nature.com/articles/s41477-026-02220-z), supplementary |
| `data/moore2019/pnas.1817074116.sd01.xlsx` | SM/GM labels | [Moore et al. 2019](https://doi.org/10.1073/pnas.1817074116), Dataset S1 |
| `data/moore2019/pnas.1817074116.sd03.xlsx` | Published model performance | same |

Withanolide cluster gene IDs were read from the authors' own analysis code
([erinreynolds/withania_somnifera](https://github.com/erinreynolds/withania_somnifera),
`20231016_desq2.R`, commit `45b8999`). Which gene copy was actually cloned was worked out by
translating the primers in the supplementary table and matching them to protein ends.

## Running it

```
pip install -r requirements.txt
cd src
python arabidopsis_data.py    # training set from Moore labels + TAIR10
python withania_data.py       # ashwagandha test set            (~30s)
python features.py            # label sets and sequence features
python embeddings.py          # optional ESM-2 embeddings, downloads a model
python homology.py            # homology-aware folds            (~8 min)
python crossvalidate.py       # baselines and models            (~90s)
python predict.py             # score the test set, draw figures (~80s)
```

Each script writes a `report_*.txt` into `results/` alongside its data.
`src/embeddings.py` is optional: everything else runs without it, and the other scripts
pick the embeddings up automatically once the file exists.

## Design choices

**Two label sets.** Moore left most core sterol genes unlabeled, so a model trained on the
published labels never sees a sterol enzyme marked GM. `labels_plus_sterol.csv` adds 11 of them.
The ashwagandha negatives are orthologs of those same genes, so that set makes the test easier
on purpose. Both are run, and `moore` is the honest one.

**Homology-aware splits.** Proteins are grouped by similarity and each group is kept inside a
single fold, at two strictnesses: 40% identity, and any clear homology. Under the stricter one
all 140 labeled P450s land in one cluster, so the model cannot use P450s to predict P450s.

**A novelty control.** "Unfamiliarity" is 1 minus identity to the closest training protein. On
the `moore` labels it scores 0.49, a coin flip, so the models are not simply flagging unfamiliar
proteins. On `plus_sterol` it scores 0.94, which is the confound that label set introduces.

## Notes

`notes/` has working notes for each part: the data, the features, the split, the models and the results.
