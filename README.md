# Circularity in brain network construction

Code and intermediate results for:

> Deshpande G, Gupta J. Circularity in brain network construction: data-dependent steps before the train–test split
> cause leakage that cross-validation cannot detect. *Neuroinformatics* (under review).

The repository contains the scripts for every analysis, figure and table of the manuscript and its supplement,
together with the intermediate results from which each figure, table and reported value is computed (`expected/`).
`check_against_expected.py` compares a rerun with the reported results. The steps of the literature review that
called PubMed and a language model are included as code with their complete saved outputs; the steps that are not
included are listed under *Literature review*.

## Contents

| Folder | Analysis | Manuscript |
|---|---|---|
| `demonstration/` | Previously reported connectivity results of the ADNI sample (Zhao et al. 2019): properties of the networks as constructed, test-network-only and matched-construction controls, construction settings, additional controls and baselines | Figures 1, 4, 5; Table 1 |
| `simulation/` | Controlled simulation of construction-stage circularity | Figure 2; Table S1 |
| `adhd200/` | Replication in the ADHD-200 sample: per-participant effective connectivity with surrogate *p*-values, then networks built from each participant's own data and with pooled steps, under identical cross-validation | Figure 3; Table S2 |
| `literature_review/` | Review of predictive-modelling studies and of the literature on circular analysis and data leakage; classification of a sample of studies by two raters | Tables 2, 3, S3–S5 |
| `make_tables.py` | Writes every table as CSV from the result files | Tables 1–3, S1–S5 |
| `expected/` | Results as reported in the manuscript | — |

Table 4 (reporting items) involves no computation. Two result files are named after their content rather than their
table number: `tableS1_review_studies.csv` holds the studies of Supplementary Table S3, and `table2_category_A.csv`
the category-A studies of Table 2 and Supplementary Table S4.

## Installation

The reported results were computed with Python 3.11 and the package versions in `environment.yml` (conda-forge):

    conda env create -f environment.yml && conda activate network-construction-circularity

With this environment every analysis rerun from the repository reproduces the reported values exactly (see
*Exact reproduction*). `requirements.txt` pins the same package versions for `pip`; the PyPI builds of NumPy and SciPy
use a different build of the linear-algebra library, with which a few values differ slightly (*Exact reproduction*).

## Data

See `data/README.md`. The ADNI connectivity matrices are available to qualified researchers from ADNI and are not
distributed here. The ADHD-200 time series analysed are attached to the repository's release; their source files,
the review records and the rating workbooks are described in the same file.

## Running the analyses

`run_all.sh` runs every step that needs neither the cluster nor a language model, writes the results to `results/`,
and compares them with `expected/` (exit status 1 if any result differs):

    bash run_all.sh ADNI_DIR    # folder containing deconvolved/SEC, deconvolved/SEC_pvalue, deconvolved/SFC

Without the ADNI files, `bash run_all.sh` runs the remaining steps and draws Figure 5 from the reported sweep.
Figure 3 is drawn from the reported ADHD-200 results, because the ADHD-200 analysis needs a cluster. The individual
steps, run from the repository's top folder (paths of inputs are relative to the current folder; outputs are written
to it):

| Step | Command | Output | Time* |
|---|---|---|---|
| Networks as constructed and controls | `python demonstration/18_verify_demonstration.py --data-root ADNI_DIR` | `demonstration_verification.json` | 2 min |
| Construction settings | `python demonstration/20_threshold_sweep.py --data-root ADNI_DIR --receipt demonstration_verification.json` | `threshold_sweep_demonstration.json` | 2 min (8 processes) |
| Additional controls and baselines | `OMP_NUM_THREADS=4 python demonstration/19_additional_analyses.py --data-root ADNI_DIR` | `additional_analyses.json` | 10 min |
| Figure 1 | `python demonstration/15_fig_circularity.py` | `figure1_circularity.png`, `.svg` | < 1 min |
| Figure 4 | `python demonstration/16_fig_evidence.py --data-root ADNI_DIR --receipt demonstration_verification.json` | `figure4_evidence.png` | < 1 min |
| Figure 5 | `python demonstration/21_fig_threshold_sweep.py --sweep threshold_sweep_demonstration.json` | `figure5_threshold_sweep.png` | < 1 min |
| Simulation | `OMP_NUM_THREADS=1 python simulation/simulate_construction_leakage.py --reps 20 --workers 8` | `sim_results.json` | 20–40 min |
| Figure 2 | `python simulation/23_fig_simulation.py --results sim_results.json` | `figure2_simulation.png` | < 1 min |
| ADHD-200 analysis set | `python adhd200/00_prepare_adhd200.py --data-dir ADHD_DIR` | `adhd_inc_timeseries.npz`, `adhd_subjects.csv` | < 1 min |
| ADHD-200 connectivity and surrogates | `OMP_NUM_THREADS=1 python adhd200/adhd_surrogates.py --input adhd_inc_timeseries.npz --n-surr 1000 --workers 96` | `out/adhd_ec_pvalues.npz` | 30 min on a 96-core node |
| ADHD-200 constructions | `OMP_NUM_THREADS=1 python adhd200/adhd_constructions.py --input out/adhd_ec_pvalues.npz --workers 32` | `adhd_results.json` | one cluster node |
| Figure 3 | `python adhd200/24_fig_adhd_replication.py --results adhd_results.json` | `figure3_adhd200.png` | < 1 min |
| Review counts | `python literature_review/22_recount_review.py` | `review_recount.json` | < 1 min |
| Review study tables | `python literature_review/build_study_tables.py [--fulltext DIR]` | `tableS1_review_studies.csv`, `table2_category_A.csv` (`*_unchecked.csv` without `--fulltext`) | < 1 min |
| Rater agreement | `python literature_review/score_checking.py --c1 literature_review/ratings/ratings_rater_1.xlsx --c2 literature_review/ratings/ratings_rater_2.xlsx --model literature_review/ratings/model_classifications.csv` | `checking_agreement.json` | < 1 min |
| Rating summary and estimates | `python literature_review/summarise_ratings.py --r1 literature_review/ratings/ratings_rater_1.xlsx --r2 literature_review/ratings/ratings_rater_2.xlsx --model literature_review/ratings/model_classifications.csv --agreement checking_agreement.json --table2 table2_category_A.csv` | `ratings_summary.json`, `table2_rater_judgements.csv` | < 1 min |
| Tables | `python make_tables.py --results expected --out tables` | `tables/*.csv` | < 1 min |

The figure scripts read the reported results in `expected/` when no input is given.

\* On a 10-core Apple M-series laptop, except the ADHD-200 connectivity and constructions, which were run on one node
of a Linux cluster.

## Exact reproduction

All random elements (permutations, surrogates, cross-validation splits, bootstrap, simulated data) use fixed seeds.

**Rerun from this repository.** In the environment of `environment.yml` (macOS arm64), the ADNI demonstration,
the additional controls, the simulation, the ADHD-200 analysis set, the literature-review counts and tables, the
rater agreement and estimates, all tables and all figures were rerun from this repository with `run_all.sh` and
reproduced the reported values exactly. Figures 1, 3, 4 and 5 were pixel-identical to the published images. In
Figure 2 the individual samples are drawn with a horizontal jitter assigned in the order of the rows of
`sim_results.json`, which depends on the order in which worker processes finish; a rerun therefore plots the same
values with slightly different jitter, and the figure drawn from `expected/sim_results.json` is pixel-identical to
the published one.

**ADHD-200 connectivity and constructions.** These two cluster steps were not rerun. Instead, the files used on the
cluster were compared with this repository by MD5 checksum:

| File | MD5 | |
|---|---|---|
| `adhd_inc_timeseries.npz` (input of `adhd_surrogates.py`) | `797a833216b8dafebf6b56111267c4d8` | identical to the file produced by `00_prepare_adhd200.py` and to the release file |
| `adhd200/adhd_surrogates.py` | `671f17f7e43f438b67c1fcbe7127f778` | identical |
| `adhd_ec_pvalues.npz` (output of `adhd_surrogates.py`, input of `adhd_constructions.py`) | `7820ad93bf5037cfcf7c096e242ab525` | same file in both jobs |
| `adhd200/adhd_constructions.py` | run: `a5035f09cb1776ce46d3ba3bab0b3b36`; here: `8fe2db3639a5f346948729475aceaebc` | code identical; the description at the top of the file was corrected afterwards to list all four permutation tests the code runs |
| `expected/adhd_results.json` (output of `adhd_constructions.py`) | `00d36fe66cec5ea53a29fdec1e34e1b3` | identical |

Both steps ran on Linux x86-64 with Python 3.11.16, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1 and OpenBLAS
0.3.34 (conda-forge), with `OMP_NUM_THREADS=1`.

**Settings that matter.** Logistic regression (`19_additional_analyses.py`, `adhd_constructions.py`,
`simulate_construction_leakage.py`) is fitted with scikit-learn's L-BFGS solver at its default tolerance; in
`19_additional_analyses.py` and in the continuous-connectivity baselines of `adhd_constructions.py` the input is in
single precision. The solver therefore stops at a point that depends on the linear-algebra library and the number
of threads it uses, and a few test participants near the decision boundary can be assigned differently. The
reported values were obtained with `OMP_NUM_THREADS=4` for `19_additional_analyses.py` and `OMP_NUM_THREADS=1` for
the simulation (any number of worker processes) and for `adhd_constructions.py`, as in `run_all.sh`.

Two checks show the size of the effect. Rerunning `19_additional_analyses.py` with one thread instead of four, in
the same environment, changed 20 logistic-regression values and nothing else, by at most 0.9 percentage points in balanced accuracy
and three participants in any count. Rerunning everything with the PyPI packages of `requirements.txt` changed 24
logistic-regression values of `19_additional_analyses.py` (up to 1.5 percentage points and two participants) and,
in the simulation, the nearest-centroid leave-one-out accuracy of the within-fold construction at λ = 1 in 38 of
its 60 runs (3 effect sizes × 20 samples), which changes 3 cells of Table S1 by at most 0.4 percentage points. In that setting every held-out network is
the same training-set mean, so its assignment is decided by rounding. All other values were identical, and every
changed value stays on the same side of chance.

## Literature review

The search, screening, retrieval and assessment steps (`literature_review/review_code/01`–`05`) queried PubMed and
a large language model. Their complete outputs (model identifier, answers, quotations and decisions for every study)
are in `literature_review/review_records/`, so every reported count and table is recomputed from them without
repeating those steps (`22_recount_review.py`, `build_study_tables.py`). To rerun the model steps, supply a function
`llm(requests, max_concurrency=...)` that takes a list of request dicts (`prompt`, `system`, `model`, `max_tokens`)
and returns a list of `{"text": ...}` results in the same order.

Not included as code: the scripts that called stages 02, 04 and 05 in sequence and wrote the record files, the
drawing of the random samples (the unflagged control sample, the retest sample and the rater sample; the samples
drawn are identified in the records), and the retrieval of article texts through CrossRef text-and-data-mining
links and Semantic Scholar, which `03_retrieve.py` does not implement. The source of every article text is recorded
in `review_records/retrieval_log_*.json`.

The published abstracts and article texts are not redistributed, because most are under copyright. The abstracts
can be re-fetched from PubMed with `01_search.py`. Quotations in the tables were checked against the full articles;
with readers' own copies of the articles (one plain-text file per study, named by PMID), `build_study_tables.py
--fulltext DIR --check` repeats that check.

`literature_review/ratings/` holds the two raters' completed workbooks and the model's classifications of the same
80 studies. The raters are identified only as Rater 1 and Rater 2.

## Licence

The code is released under the MIT licence (`LICENSE`). The ADNI data are not part of this repository and remain
subject to the ADNI data use agreement; the ADHD-200 data are subject to the terms given in `data/README.md`.
