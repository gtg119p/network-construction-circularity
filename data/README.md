# Data

## ADNI demonstration (`demonstration/`)

The connectivity results analysed here were reported by Zhao et al. (2019) from resting-state fMRI of the
Alzheimer's Disease Neuroimaging Initiative (ADNI): per-participant effective connectivity (correlation-purged
Granger causality, model order 5), its per-connection *p*-values, and functional connectivity, for 200 regions
(Craddock et al. 2012) in four groups (NC, EMCI, LMCI, AD; 132 participants). ADNI data are available to qualified
researchers from ADNI (https://adni.loni.usc.edu) under its data use agreement and are therefore not distributed
here. The scripts read twelve files from one folder, passed as `--data-root`:

| File | Content | SHA-256 |
|---|---|---|
| `deconvolved/SEC/NC1_EC.mat` | effective connectivity, 200 × 200 × participants (element (i, j): from j to i) | `2ef085f27d869ccc995015a2e8f8b976ae85505167c19a626b3ebf18417956b0` |
| `deconvolved/SEC/EMCI1_EC.mat` | | `fedf62241a1097ed60f09c177ec00ebe16aa94d57088da6e1292fc0ab9b52853` |
| `deconvolved/SEC/LMCI1_EC.mat` | | `106f68fbd6a3d018dcb2a911d0f8bbb36e1620efa10bf3ee08178737e047be3c` |
| `deconvolved/SEC/AD1_EC.mat` | | `3ffd00b5437acf78b17d9dfc3da95efb8b67571243113770ebee658fe10f584d` |
| `deconvolved/SEC_pvalue/p_NC1.mat` | per-connection *p*-values of the effective connectivity | `0b42d0978bd0e8405675270551194ce644e025801dd71d283187eda1e99fa126` |
| `deconvolved/SEC_pvalue/p_EMCI1.mat` | | `5c0fd23aa8a5b454ae563b4d944ebc8e48b900bdc3aabe7bd9a3681bca5affbb` |
| `deconvolved/SEC_pvalue/p_LMCI1.mat` | | `4cb8d577b92da649d69226fbb1745eca8b4ab68aa0787763614077053ac25138` |
| `deconvolved/SEC_pvalue/p_AD1.mat` | | `e09096a8c27ee0ba2536158e3b42587ed62275c6c4665cd2a7226e9b051ebb8d` |
| `deconvolved/SFC/NC1_FC.mat` | functional connectivity (Pearson correlation) | `eb18102e9759002e3cd7badc2b98e0eb9d24eb2ce0d12346761e076bc1397f81` |
| `deconvolved/SFC/EMCI1_FC.mat` | | `4c387e0da53cfcda9c722e20dc7e8da691e2664c78822f7620008e3b1d90743b` |
| `deconvolved/SFC/LMCI1_FC.mat` | | `4ffeffc7c096a6656165d2b3eb393be5b1a9de253f67f6bacb5d6333dcc126f2` |
| `deconvolved/SFC/AD1_FC.mat` | | `997a8d79ac92c48896b307fe4b78a8e75d4b59f6e99ba3efd87bcefeeebde4de` |

Each file holds one variable: `<G>1_conmat` in the effective-connectivity files, `p_<G>1` in the *p*-value files and
`<G>1_FC` in the functional-connectivity files, where `<G>` is the group (NC, EMCI, LMCI, AD).
`demonstration/roi_labels.csv` gives the anatomical name of each region.

## ADHD-200 replication (`adhd200/`)

The ADHD-200 data are publicly available (https://fcon_1000.projects.nitrc.org/indi/adhd200/). The analysis used
time series preprocessed with the Athena pipeline of the ADHD-200 Preprocessed repository (Bellec et al. 2017),
parcellated into the 190 regions of its CC200 atlas and deconvolved (Wu et al. 2013).

- `adhd_inc_timeseries.npz` (106 MB; SHA-256 `bb2d85384803d6040606cdc9f201b7efb2547687fae977d6a70f4dea5fa851f9`),
  attached to this repository's release (v1.0) because of its size, holds the time series of the 782 participants
  analysed, with their identifiers, sites and diagnoses. It is the input of `adhd_surrogates.py`.
- The ADHD-200 Sample may be used for non-commercial research, provided that the datasets used are cited and their
  funding acknowledged; derivatives of the ADHD-200 Preprocessed repository carry the request that the repository
  and pipeline be cited (Bellec et al. 2017). These terms, not the MIT licence of the code, apply to
  `adhd_inc_timeseries.npz`.
- `expected/adhd_subjects.csv` lists all 930 participants of the source files with inclusion and the reason for any
  exclusion.
- `00_prepare_adhd200.py` produces both files from the source files `ts_adhd_dc.mat` (SHA-256
  `d46c893b19d1723c9bb89730babdaf9ef8decc564ff6d99d26ad22345090b9da`) and `ADHD_Data_info_all.xlsx` (SHA-256
  `b3960028f8d129e3c34b5c8f597300363ec9c71ec85aa74072ab989b440d0840`).
- The output of `adhd_surrogates.py` (`adhd_ec_pvalues.npz`, 240 MB) is not distributed; it is recomputed from
  `adhd_inc_timeseries.npz` in about 30 minutes on a 96-core node.

## Literature review (`literature_review/`)

- `review_records/`: search results (without abstracts), screening and assessment outputs, and bibliographic
  metadata from CrossRef, for every study.
- `ratings/`: the two raters' workbooks and the model's classifications of the 80 checked studies.

## Simulation (`simulation/`)

No external data; the simulated data are generated from fixed seeds.
