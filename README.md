# miRBurden

**Personalized microRNA pathway burden scoring.** miRBurden turns each person's miRNA profile into pathway burden scores: a pathway scores high in a person when the miRNAs that are abundant in that person target many genes of that pathway. It works in two modes:

- **With only a miRNA matrix** (`mirburden profile`): every sample's burden score for every pathway, independent of any disease or outcome, with optional analyses (group comparisons, trait associations with or without clinical covariates, clusters of samples, and a specificity check against randomized target maps).
- **With an outcome** (`mirburden run`): miRBurden *learns, for your outcome, how to build the scores* (which target map, gene sets, gene weights and scoring rule work best) inside cross-validation, without information leakage, and returns an honest accuracy estimate, the scores of the ensemble and of the best formulas for every person, and a model that scores new samples.

This is the software of the paper:

> Kara K, Cakmak A. **miRBurden: personalized microRNA pathway burden scoring.** Submitted to *Nucleic Acids Research* (2026).

Across 42 cohorts and 18,102 people, miRBurden outperformed miRNA-level ridge regression, AutoML and 15 machine-learning classifiers trained on the same miRNAs on average, though not in every cohort. The tool tells you, with a paired test in the same folds, whether it does in yours. The code that reproduces every number of the paper is in the companion repository [mirburden-study](https://github.com/itu-bioinformatics-database-lab/mirburden-study). This repository is the tool for your own data. It runs the same computation as the paper; `tests/test_paper_equivalence.py` checks it against a verbatim copy of the paper's code.

---

## Contents

- [Which command do I need?](#which-command-do-i-need)
- [What you get](#what-you-get)
- [Install](#install)
- [Quick start: the demo](#quick-start-the-demo)
- [Tested on real data](#tested-on-real-data)
- [Your data and preprocessing](#your-data-and-preprocessing)
- [Mode 1: profile, with only a miRNA matrix](#mode-1-profile-with-only-a-mirna-matrix)
- [Mode 2: run, with an outcome](#mode-2-run-with-an-outcome)
- [Resources: target maps, gene sets, gene weights](#resources-target-maps-gene-sets-gene-weights)
- [Outputs of run](#outputs-of-run)
- [Scoring new samples](#scoring-new-samples)
- [How it works](#how-it-works)
- [Choosing settings](#choosing-settings)
- [Interpreting the results](#interpreting-the-results)
- [Python API](#python-api)
- [Tests](#tests)
- [FAQ and troubleshooting](#faq-and-troubleshooting)
- [Citation](#citation)

---

## Which command do I need?

| You have | You want | Command |
|---|---|---|
| a miRNA matrix | every sample's burden score for every pathway | `mirburden profile --mirna M.csv --resources R --out OUT` |
| a miRNA matrix and sample information (groups, traits, clinical data) | which pathways differ between groups or follow a trait, adjusted for clinical covariates if you wish, and whether that depends on the real targets | `mirburden profile ... --annotation info.csv --compare diagnosis --correlate age --adjust-for sex` |
| a miRNA matrix | the scores of every configuration (all target maps, dilutions, gene sets, weights and scoring rules) | `mirburden profile ... --all-configurations` |
| a miRNA matrix and an outcome to predict (case/control, stage, score) | the best way to score pathways for that outcome, its honest accuracy, the ensemble's and the best formulas' scores for every person, and a model | `mirburden run --mirna M.csv --outcome O.csv --resources R --out OUT` |
| the same, plus clinical covariates | whether miRNAs add to the covariates, and the combined model | `mirburden run ... --covariates C.csv` |
| a model from `run` and new samples | predictions and pathway scores for the new samples | `mirburden score --model OUT/model.pkl --mirna NEW.csv --out NEW` |

Before either mode, `mirburden fetch-resources` gets the target maps and gene sets once, and `mirburden check` reads your files exactly as the run will and says what it found. Every command explains its options with `--help`.

## What you get

### From `profile` (no outcome needed)

| | Where |
|---|---|
| **Every sample's burden score for every pathway**, standardized on all samples or on a reference group you name (0 = reference average, unit = one reference SD) | `pathway_scores.tsv` |
| The unstandardized sums (SUM rule), comparable between cohorts on the same platform | `pathway_scores_raw.tsv` |
| Each sample's pathways with the highest burden, and the miRNAs that drive each of them in that sample | `person_top_pathways.tsv` |
| Each pathway's size, targeted genes, targeting miRNAs and score distribution | `pathways.tsv` |
| The samples' main axes of variation, and figures | `pca.tsv`, `figures/` |
| *with `--compare`*: pathways that differ between groups (Mann-Whitney or Kruskal-Wallis; linear models with `--adjust-for`), FDR | `group_comparison.tsv` |
| *with `--correlate`*: pathways associated with numeric traits (Spearman; partial Spearman with `--adjust-for`), FDR | `trait_associations.tsv` |
| *with `--clusters`*: groups of samples with similar pathway profiles, and the pathways that set each apart | `clusters.tsv`, `cluster_summary.tsv` |
| *with `--rewired N`*: whether the associations depend on which genes the miRNAs target, tested against N randomized target maps of the same shape | column `p_specificity`, REPORT |
| *with `--all-configurations`*: all of the above for every configuration | `configurations/`, `configurations.tsv` |

### From `run` (with an outcome)

| Question you can answer | Where |
|---|---|
| **How well do miRNA pathway scores predict my outcome, honestly?** Out-of-fold AUC (binary) or Spearman correlation (ordinal or continuous) of the miRBurden ensemble and the selected formula, with 95% intervals, AUPRC, balanced accuracy, sensitivity, specificity, F1 and MCC | `performance.tsv`, `REPORT.md`, printed at the end |
| **Is that better than modelling the miRNAs directly?** The same for miRNA ridge regression on the same folds, with paired DeLong tests | `comparisons.tsv` |
| **Do miRNAs add to my clinical covariates?** Covariates alone, miRNA ridge + covariates, miRBurden + covariates | `performance.tsv`, `comparisons.tsv` |
| **Do pathways add to the miRNAs themselves?** The hybrid stacks the ensemble's configurations together with miRNA ridge (and, with covariates, the clinical model) | `performance.tsv`, `comparisons.tsv` |
| **How stable is the estimate?** Repeated cross-validation on different fold splits: mean, SD, range, and in how many splits each model won | `performance_over_repeats.tsv`, `comparisons_over_repeats.tsv` |
| **Which pathway scoring works for this outcome?** Every configuration's performance, and the effect of each design choice | `configurations.tsv`, `design_choices.tsv` |
| **Every person's pathway scores**, under the selected formula, the best formula, and (with `--save-scores`) every ensemble member or every configuration; the ensemble's risk of each person split exactly into pathway contributions | `person_pathway_scores*.tsv`, `scores/`, `person_ensemble_pathway_contributions.tsv` |
| **Who is at high risk?** Each person's out-of-fold risk, risk quintile and the three pathways that raise it most | `person_risk.tsv` |
| **Can I apply it to new samples?** A model fitted on all samples: the ensemble and the hybrid (with and without covariates) and both formulas | `model.pkl` (`mirburden score`) |
| **What exactly was done?** Every preprocessing and scope choice, the versions and the run time | `REPORT.md` (Settings), `summary.json`, `run_log.txt` |

## Install

Python 3.9 or newer.

```bash
git clone https://github.com/itu-bioinformatics-database-lab/mirburden.git
cd mirburden
pip install .
```

or with conda:

```bash
conda env create -f environment.yml
conda activate mirburden
pip install .
```

Check:

```bash
mirburden --version
```

Dependencies are NumPy, pandas, SciPy, scikit-learn and Matplotlib. The tool was tested with Python 3.11 (NumPy 1.26, pandas 2.2, scikit-learn 1.5, the versions of the paper) and Python 3.13 (NumPy 2.5, pandas 3.0, scikit-learn 1.9). For Excel input, run `pip install ".[excel]"`.

## Quick start: the demo

```bash
mirburden demo --out mirburden_demo
```

This writes a synthetic cohort of 300 samples (`--samples` changes the number) with a planted pathway effect, and synthetic resources in the real file formats. It then runs both modes: `run` with the outcome (and scores 25 new samples with the model), and `profile` on the same miRNA matrix without it (with a group comparison, clusters and a specificity check). It takes under a minute. Open `mirburden_demo/results/REPORT.md` and `mirburden_demo/profile/REPORT.md`.

```
mirburden_demo/
├── data/               mirna.csv, outcome.csv, covariates.csv
├── resources/          targets/, genesets/, weights/
├── results/            run: REPORT.md, tables, figures, model.pkl
├── new_samples_scored/ score: predictions and pathway scores of new samples
└── profile/            profile: REPORT.md, pathway_scores.tsv, analyses, figures
```

## Tested on real data

Before release the tool was run, end to end, on two public cohorts with openly available resources only: miRDB and MSigDB legacy target maps, and GO BP, GO MF, GO CC, KEGG and Reactome gene sets from MSigDB 7.5.1 (UNIFORM gene weights; no miRTarBase, TarBase, CRISPR screens or gnomAD, so a smaller space than the paper's). Both cohorts were given as GEO provides them.

| Cohort | Data as given | Choices | miRBurden ensemble | miRBurden hybrid | miRNA ridge |
|---|---|---|---|---|---|
| GSE120584, serum, 3D-Gene arrays: 1,021 Alzheimer's disease vs 288 controls | series matrix: log2 values, miRBase accessions (MIMAT...) in rows | `--preset standard`, covariates age, sex, APOE4 | AUC 0.826 (0.795–0.857); with covariates 0.906 | 0.856; with covariates 0.916 | 0.857; with covariates 0.919 |
| GSE180193, serum, small RNA-seq: 61 drug-naive Parkinson's disease vs 58 controls (one site) | raw read counts with spike-ins, miRNAs in rows | `--normalize cpm --preset thorough` | AUC 0.705 (range over 5 fold splits 0.680–0.730) | 0.705 | 0.649 (0.620–0.674) |

The two cohorts show the two situations a researcher can meet. In the Parkinson's cohort the pathway representation was better than modelling the miRNAs directly in every one of five fold splits (mean +0.056 AUC, range +0.037 to +0.085). In the dementia serum cohort it was worse (−0.031, DeLong P = 0.0001), as the paper also found for this cohort with its full resources. The tool reports both, so the researcher sees which representation carries the signal in their data. The hybrid followed the better of the two in each cohort (0.856 and 0.705), without exceeding it. Run times on two cores: 19 minutes for GSE120584 and 33 minutes for GSE180193 with five repeats.

**`profile` on the same data, without an outcome.** All 1,601 GSE120584 samples (Alzheimer's disease, controls, dementia with Lewy bodies, vascular dementia, MCI) were profiled from the miRNA matrix alone in 22 seconds (5,265 GO pathways, default configuration). With the annotation (`--reference diagnosis=NC --compare diagnosis --compare-order NC AD --adjust-for age sex --correlate age --clusters auto --rewired 100`; 10 minutes), 44 pathways differed between Alzheimer's disease and controls at FDR < 0.05 and 4,891 were associated with age. The specificity check showed that, as a whole, neither result depends on which genes the miRNAs target: randomized target maps of the same shape gave 82 and 4,962 significant pathways on average (P = 0.91 and 0.94). Pathway by pathway, 12 of the 44 group differences were map-specific, all of them stronger with the real targets than on the randomized maps, and so were 34 of the 4,891 age associations. These are the pathways whose role the targets support; the rest could appear with any map, which is the paper's main caution. In the synthetic demo, the same check singles out exactly the three pathways in which the effect was planted.

## Your data and preprocessing

The only file both modes need is the **miRNA matrix** (CSV, TSV, TXT, Excel or Parquet, gzipped or not; the first column holds the sample IDs or the miRNA names): samples × miRNAs or miRNAs × samples, with abundance values (counts, CPM, normalized intensities) or log2 values. Sample information (groups, traits, outcome, clinical covariates) is a second table whose first column is the sample ID; one clinical table can serve as the annotation of `profile` and as the outcome and covariate file of `run`.

miRNA names in any common form are recognised (`hsa-miR-21-5p`, `miR-21`, `hsa-mir-21`, `hsa-miR-20a_hsa-miR-20b`, older names such as `hsa-miR-199a*`), and so are miRBase accessions (`MIMAT0000062`, as in many GEO series matrices and array annotations), which are translated with a table of miRBase release 22 that ships with the package. Control probes, spike-ins and other non-miRNA rows are ignored. A GEO series matrix's table, with miRNAs in rows and samples in columns, can be used as it is. As in the paper, the unit is the miRNA stem: arms and paralogous precursors are summed on the linear scale, so that every platform and every target database meet on the same keys.

### Preprocessing: your choice

miRBurden applies **no preprocessing that you did not ask for**. What it does by itself is only to read the data: it detects whether values are log2 or linear (`--scale` overrides), translates miRBase accessions, sums arms and paralogues into miRNA stems (the unit of the method) and ignores non-miRNA rows such as spike-ins and control probes. It says in the log what it found. If your values look like raw read counts and you did not ask for normalization, it warns you.

| Option | Default | What it does |
|---|---|---|
| `--normalize none\|cpm\|auto` | `none` | `cpm`: counts per million of the reads on miRNAs, sample by sample (for raw small RNA-seq counts; no information crosses between samples, so there is no leakage). `auto`: cpm only if the values are raw counts. Normalize arrays (and anything else) before miRBurden as your platform requires |
| `--min-expression V --min-samples F` | off | keep only miRNAs with a value of at least `V` (after normalization, linear scale) in at least a fraction `F` of the samples (default `F` 0.1). Outcome-blind |
| `--max-missing F` | 0.2 | drop miRNAs missing in more than a fraction `F` of the samples; other missing values are set to half the miRNA's smallest positive value |
| `--scale auto\|abundance\|log2` | auto | how the values are given (log2 values are converted back to the linear scale, which the method needs together with the log scale) |

New samples are scored with the preprocessing of the model, which is stored in `model.pkl`.

The same options work in `profile`, `run` and `check`.

## Mode 1: profile, with only a miRNA matrix

```bash
mirburden fetch-resources --dir mirburden_resources                       # once
mirburden check   --mirna my_mirna.csv --resources mirburden_resources     # seconds: how your data were read
mirburden profile --mirna my_mirna.csv --resources mirburden_resources --out my_profile
```

That is all: `my_profile/pathway_scores.tsv` holds every sample's burden score for every pathway, and `my_profile/REPORT.md` explains every file. No outcome, no disease label and no learning are involved, so the scores mean the same whatever the disease.

### Which scores: the configuration

A configuration is one target map × dilution × gene-set collection × gene weight × scoring rule. Without an outcome there is nothing to learn the best one from, so by default `profile` follows the average design rules of the paper:

| Part | Default | Why (paper) | Change it with |
|---|---|---|---|
| target map | consensus of miRTarBase and TarBase if present, then miRTarBase, TarBase, TargetScan, miRDB | maps were nearly interchangeable | `--maps NAME ...` or `--maps all` |
| dilution | 1 (every miRNA has the same total influence) | the configuration fixed in advance in the paper | `--dilutions 0 0.5 1` or `all` |
| gene sets | GO biological processes | best collection in 34 of 42 cohorts | `--collections KEGG GOMF ...` or `all` |
| gene weight | UNIFORM | disease-independent; curated disease lists hurt | `--weights CONSTRAINT ...` or `all` |
| scoring rule | SUM for arrays, LOGSUM for sequencing (`--platform array\|sequencing`) | the best rule depended on the platform | `--scoring ZSUM ...` or `all` |

**Which configuration should I use?** The configuration decides which signal the scores capture: in the demo, the planted pathways come out on top only with the scoring rule and dilution that generated them. Three ways to choose, best first: (1) a formula learned by `run` on another cohort with a related outcome (`--configuration` with the ID from its `formula.json`; the paper shows such formulas carry over between Alzheimer's disease cohorts); (2) the defaults above, the paper's average rules; (3) `--all-configurations`, to see how much your conclusions depend on the choice. A formula learned by `run` on the same samples and outcome can be used too, but a comparison by that same outcome is then optimistic, because the configuration was chosen for it.

Every value you list is combined with the others, `all` takes every value found in your resources, and `--all-configurations` takes every combination (each gets its own folder under `configurations/`, summarised in `configurations.tsv`; tables are gzipped and figures drawn for the first five unless `--figures-all`). `--configuration ID` uses a configuration by its ID, for example a formula found by `run` on another cohort (`formula.json`).

### Relative to whom: the reference

Scores are standardized on all samples unless you name a reference: `--reference diagnosis=control` (a column and value of the annotation file) or `--reference-samples ids.txt`. A score of 2 then means two control SDs above the control average, which makes "burden" literal and comparable between groups.

### Optional analyses

Each runs only when you ask for it, and all of them use the annotation table (`--annotation info.csv`, first column the sample ID):

| Option | Analysis |
|---|---|
| `--compare COLUMN [--compare-order A B]` | pathway burden between groups. Two groups: Mann-Whitney test, AUC and difference in reference SD; more groups: Kruskal-Wallis. Benjamini-Hochberg FDR. `--compare-order` sets the baseline and can select two of several groups |
| `--correlate COLUMN ...` | Spearman correlation of every pathway with numeric traits (age, MMSE, a biomarker level), FDR |
| `--adjust-for COLUMN ...` | clinical covariates: groups are then compared with a linear model (score ~ group + covariates) and traits by partial Spearman correlation. A trait is never adjusted for itself |
| `--clusters auto\|K` | k-means on the principal components of the pathway profiles (K by silhouette with `auto`), the pathways that set each cluster apart, and clusters against groups |
| `--rewired N` | specificity, as in the paper: the scores are rebuilt on N degree-preserving randomized target maps (every miRNA keeps its number of targets, every gene its number of targeting miRNAs). For each pathway, the association with the real map is compared with its distribution over the randomized maps (deviation in SDs of that distribution, FDR over all pathways); a pathway is `map_specific` when its association is significant and this deviation is too. The report also compares the number of significant pathways with the real map and with the randomized maps. 100 maps are a good number |
| `--top N` | pathways listed per sample in `person_top_pathways.tsv` (default 10) |
| `--no-figures`, `--figures-all`, `--compress` | no figures; figures for every configuration (default: the first five); gzip the score tables (automatic with more than five configurations) |

```bash
mirburden profile --mirna my_mirna.csv --resources mirburden_resources --out my_profile \
                  --annotation clinical.csv --reference diagnosis=control \
                  --compare diagnosis --compare-order control AD --correlate MMSE --adjust-for age sex \
                  --clusters auto --rewired 100
```

On 1,601 serum samples with 5,265 pathways this takes about 20 seconds without `--rewired`, plus a few seconds per randomized map.

## Mode 2: run, with an outcome

You need the miRNA matrix, an outcome file (sample ID and an outcome: binary such as case/control or 1/0, or ordinal/continuous such as stage or a score) and, optionally, clinical covariates (numeric or categorical). The outcome and covariates can come from one clinical table: `--outcome clinical.csv --outcome-column diagnosis --covariates clinical.csv --covariate-columns age sex`.

**1. Get the resources** (once; see [Resources](#resources-target-maps-gene-sets-gene-weights)):

```bash
mirburden fetch-resources --dir mirburden_resources
```

**2. Check your inputs and choose the scope** (seconds to a minute):

```bash
mirburden check --mirna my_mirna.csv --outcome my_outcome.csv --outcome-column diagnosis --case AD \
                --resources mirburden_resources --preset standard
```

This reads everything exactly as `run` will (`--no-estimate` skips the timing), reports how the values were read, how many samples match, how many of your miRNAs have targets in each map and how many configurations the chosen scope holds, and estimates the run time by timing a sample of the work.

**3. Run:**

```bash
mirburden run --mirna my_mirna.csv --outcome my_outcome.csv --outcome-column diagnosis --case AD \
              --covariates my_covariates.csv --covariate-columns age sex \
              --resources mirburden_resources --preset standard --out results_my_cohort --workers 8
```

At the end the main results are printed; everything is in `results_my_cohort/` (see [Outputs of run](#outputs-of-run)). When a person has several samples, give `--group-column person_id`: all samples of a person then stay in one fold.

### Scope: how much to try, how thoroughly to validate

The scope sets how many pathway representations are tried and how thoroughly they are validated. Selection always happens inside the training folds, so a larger scope does not inflate the estimate; it costs time.

| Preset | Configuration space | Validation | Use it for |
|---|---|---|---|
| `quick` | 2 dilutions × 3 scoring rules | one 10-fold cross-validation | a first look, large cohorts |
| `standard` *(default)* | 3 dilutions × 5 scoring rules (the paper) | one 10-fold cross-validation | the analysis |
| `thorough` | 3 dilutions × 5 scoring rules (the paper) | 10-fold cross-validation repeated on 5 fold splits | final numbers with their spread |

Each preset uses every target map, collection and gene weight in your resources folder. Any part can be set directly:

| Option | Meaning |
|---|---|
| `--maps`, `--collections`, `--weights` | which target maps, gene-set collections and gene weights to use (names as printed by `check`) |
| `--dilutions 0 0.5 1` | dilution of each miRNA's effect by its number of targets (0 = none, 1 = full) |
| `--scoring SUM LOGSUM ZSUM ZIDF PLAGE` | scoring rules (see [How it works](#how-it-works)) |
| `--folds 10` | folds of the cross-validation (the paper: 10) |
| `--repeats N` | repeated cross-validations on different fold splits |
| `--top-library 200` | configurations stacked in the ensemble (the paper: 200) |
| `--seed 1` | seed of the fold split (repeat r uses seed + r) |
| `--workers N` | parallel processes (default: all cores but one) |

**Run time** grows with the number of samples, pathways, configurations and repeats; `check` estimates it. On two cores, 1,309 serum samples with 2 target maps and 5 collections (132 configurations) took 19 minutes. Use `--preset quick`, fewer maps or collections, or more workers to go faster.

### Pathway scores of every configuration

`run` always writes every person's pathway scores under the selected formula and the best formula, and the ensemble's risk of every person split into pathway contributions. `--save-scores members` adds the scores of every configuration in the final ensemble, and `--save-scores all` those of every configuration evaluated, in `scores/` (one gzipped table per configuration, listed in `scores/index.tsv` with its out-of-fold accuracy and ensemble weight). They are the same computation as `profile` with that configuration.

## Resources: target maps, gene sets, gene weights

A resources folder has three subfolders. miRBurden uses every file it finds there, so the configuration space is what you put in:

```
mirburden_resources/
├── targets/     target maps
├── genesets/    gene-set collections, one GMT file per collection (file name = collection name)
└── weights/     gene weights (optional; UNIFORM is always available)
    ├── screens/ CRISPR screens (optional)
    └── prior/   disease gene lists (optional)
```

**Downloaded by `mirburden fetch-resources`** (open sources, the versions of the paper):

| Resource | Saved as | Source |
|---|---|---|
| miRDB predictions (MSigDB C3 MIR) | `targets/msigdb_mirdb.gmt` → map `msigdb_mirdb` | MSigDB 2024.1 |
| TargetScan 8 predictions | `targets/Summary_Counts.default_predictions.txt.zip`, `targets/miR_Family_Info.txt.zip` | targetscan.org (vert_80). The site may refuse automated downloads; the command then says so and you can save the two files from a browser |
| GO biological process, molecular function, cellular component; KEGG | `genesets/GOBP.gmt`, `GOMF.gmt`, `GOCC.gmt`, `KEGG.gmt` | Enrichr libraries (MSigDB 2024.1 as fallback) |
| Reactome, Hallmark *(optional: `--collections GOBP GOMF GOCC KEGG REACTOME HALLMARK`)* | `genesets/REACTOME.gmt`, `HALLMARK.gmt` | MSigDB 2024.1 (Enrichr as fallback) |
| gnomAD v4.1 constraint | `weights/gnomad.v4.1.constraint_metrics.tsv` → weight `CONSTRAINT` (1 − percentile rank of LOEUF) | gnomAD |

`--collections` chooses the gene-set collections, `--no-targetscan` and `--no-gnomad` skip those downloads, and files already in the folder are kept. Every download is checked: a site that answers with a web page (a bot check or a login) instead of the file is reported with the address to open in a browser, and nothing broken is kept. One target map and one collection are enough to run.

**Added by you** (their sites ask you to accept terms, or the right screen depends on your disease):

| Resource | Put it in | Notes |
|---|---|---|
| **miRTarBase** (recommended) | `targets/` (the `hsa_MTI` csv or xlsx; keep "miRTarBase" or "MTI" in the file name) | gives `mirtarbase_<release>_all`, `_strong`, and single-method maps (reporter, western, qPCR, CLIP, expression; `--no-evidence-maps` leaves these out) |
| **TarBase v9** | `targets/` (keep "tarbase" in the file name) | gives `tarbase_all`, `_high`, `_low`, `_neural`; with miRTarBase, also `consensus_mirtarbase_tarbase` |
| your own target map | `targets/` (any table with a miRNA column and a gene column) | map named after the file |
| a target library as GMT | `targets/` (one line per miRNA: MSigDB C3 MIR files, Enrichr `miRTarBase_2017` or `TargetScan_microRNA_2017`) | map named after the file |
| **CRISPR screens** | `weights/screens/` (a table with a gene column and a score or phenotype column; a DepMap gene-effect matrix also works) | weight = −score / SD, so that genes whose knock-down reduces survival count more. In the paper: CRISPRbrain neuronal survival screens for Alzheimer's disease, DepMap lineage dependencies for cancers |
| your own gene weight | `weights/` (a gene column and a numeric column) | weight named after the file |
| disease gene lists | `weights/prior/` (GMT, or one gene per line) | weight `PRIOR` = number of lists containing the gene (in the paper this hurt accuracy) |
| other gene sets | `genesets/` (any GMT, e.g. Reactome, Hallmark, Recon3D or Human-GEM subsystems) | sets of 10–500 genes are used (8–500 for RECON3D and HUMANGEM) |

The paper's design rules are a good default (Figure 5 of the paper). Gene Ontology biological processes beat KEGG and metabolic reconstructions. Target maps were nearly interchangeable. CRISPR screens of the disease cell type helped, and curated disease gene lists hurt.

## Outputs of run

`mirburden run --out DIR` writes:

| File | Content |
|---|---|
| `REPORT.md` | the report, with the figures below |
| `performance.tsv` | out-of-fold AUC or Spearman (95% CI), AUPRC, balanced accuracy, sensitivity, specificity, F1, MCC of every model |
| `comparisons.tsv` | paired tests in the same folds (DeLong for AUC; person bootstrap for Spearman) |
| `predictions_out_of_fold.tsv` | each sample's out-of-fold prediction from every model, its fold and its outcome |
| `configurations.tsv` | every configuration: out-of-fold metric, mean training LOO error, pathways, ensemble weight, folds in which it was selected |
| `design_choices.tsv` | mean change in the metric when one design choice changes and everything else is kept (the paper's design rules, for your cohort) |
| `selected_in_each_fold.tsv`, `ensemble_weights.tsv` | what the algorithm chose inside each training fold |
| `formula.json` | the selected formula and the best formula, in words, with how often the formula was selected and the best formula's (optimistic) metric |
| `formula_pathway_coefficients.tsv`, `best_formula_pathway_coefficients.tsv` | pathway coefficients of each formula, refitted on all samples |
| `person_pathway_scores.tsv` | every sample's pathway burden scores under the selected formula |
| `person_pathway_scores_best_formula.tsv` | every sample's pathway burden scores under the best formula |
| `person_ensemble_pathway_contributions.tsv` | every sample's ensemble risk (final model) split exactly into pathway contributions plus a constant; columns ordered by mean absolute contribution |
| `person_risk.tsv` | every sample's out-of-fold risk, risk quintile and the three pathways that raise its risk most |
| `model.pkl` | the fitted model (for `mirburden score`) |
| `figures/` | `performance.png`, `configuration_landscape.png`, `design_choices.png`, `risk_quintiles.png` |
| `performance_each_repeat.tsv`, `performance_over_repeats.tsv`, `comparisons_over_repeats.tsv` | with `--repeats` > 1 (or `--preset thorough`): every repeat's metrics, their mean, SD and range, and in how many repeats each model beat its reference |
| `summary.json`, `run_log.txt` | settings (preprocessing and scope), versions, headline numbers, log |

Models in `performance.tsv`:

| Model | Meaning |
|---|---|
| miRBurden ensemble | **the main model**: in each training fold, the 200 configurations with the lowest LOO error, stacked by non-negative least squares on their LOO predictions |
| miRBurden selected formula | in each training fold, the single configuration with the lowest LOO error |
| miRBurden top-10 average | the average of the ten best configurations |
| miRNA ridge | the reference: ridge regression on standardized log miRNA levels, same folds and same penalty selection |
| miRBurden hybrid (pathways + miRNAs) | the ensemble's stack with miRNA ridge added to the library of configurations, so it can draw on miRNA-level signal that the pathway scores leave out. It is evaluated on the same folds as every other model |
| Covariates only; miRNA ridge + covariates; miRBurden selected formula + covariates; miRBurden ensemble + covariates; miRBurden hybrid + covariates | with `--covariates` |
| miRBurden best formula (after the fact, optimistic) | the configuration with the best out-of-fold metric, chosen *after* seeing the held-out results. This is not a performance estimate. It is a hypothesis to test on new data |

## Scoring new samples

```bash
mirburden score --model results_my_cohort/model.pkl --mirna new_mirna.csv --out new_scores
# with covariates (uses the ensemble + covariates model):
mirburden score --model results_my_cohort/model.pkl --mirna new_mirna.csv --covariates new_cov.csv --out new_scores
```

This writes `predictions.tsv` (ensemble, hybrid, selected formula and best formula; ensemble + covariates and hybrid + covariates when covariates are given), `pathway_scores.tsv` (selected formula), `pathway_scores_best_formula.tsv`, `ensemble_pathway_contributions.tsv` (each sample's ensemble risk split into pathway contributions that add up to it) and `top_pathways.tsv`. Scoring an independent cohort with the best formula is the test the paper applies to formulas learned in one cohort. New samples must be on the same platform as the training data; the model's preprocessing (normalization) is applied to them automatically; miRNAs missing in the new file get the training median, and a warning is printed when fewer than 70% of the training miRNAs are measured.

## How it works

### The burden score

For each sample, miRBurden asks: how strongly do the miRNAs that are abundant in this sample target the genes of each pathway? With miRNA abundances *X* (samples × miRNAs), a target map *T* (miRNAs × genes: which genes each miRNA represses), gene weights *w* and gene–pathway membership *G* (genes × pathways):

$$S = X \, D_\alpha \, T \, \mathrm{diag}(w) \, G$$

- $D_\alpha$ down-weights miRNAs with many targets, so that a miRNA with 2,000 targets does not dominate every pathway ($\alpha$ = 0: no down-weighting; 1: every miRNA has the same total influence; 0.5: in between).
- The gene weights say how much each gene counts: equally (UNIFORM), by intolerance to loss of function (CONSTRAINT, from gnomAD), or by the effect of its knock-out in a CRISPR screen of the disease's cell type.
- A pathway is used when it has at least five targeted genes with a non-zero weight and at least two targeting miRNAs.

Five scoring rules turn this into pathway scores:

| Rule | Computation | In the paper, best for |
|---|---|---|
| SUM | abundance × pathway weight, summed over miRNAs, as in a polygenic score (asinh-compressed) | serum profiled by microarray |
| LOGSUM | the total miRNA load on each gene, log-compressed, summed over the genes of the pathway (no single gene dominates) | tumours profiled by sequencing |
| ZSUM | standardized log levels × pathway weight, summed | |
| ZIDF | as ZSUM, with extra weight for miRNAs whose targets concentrate in the pathway | |
| PLAGE | first principal component of the standardized miRNAs that target the pathway (collections of up to 1,000 pathways) | |

Every score is finally standardized with a mean and SD estimated on a set of "training" samples, which is what makes the two modes differ. One **configuration** is one target map × dilution × collection × gene weight × scoring rule.

### Without a target: `profile`

1. **Read** the miRNA matrix: detect the scale, translate miRBase accessions, sum arms and paralogues into stems, drop non-miRNA rows, and apply the preprocessing you asked for (none by default).
2. **Choose the configuration(s)**: yours (`--maps`, `--dilutions`, `--collections`, `--weights`, `--scoring`, `--configuration`, `--all-configurations`), or the paper's average design rules.
3. **Score** every sample with each configuration. The training samples of the standardization are the reference: all samples, or the group you name (`--reference diagnosis=control`). Nothing about an outcome is used, so the scores are the same whatever disease or question follows.
4. **Describe** each sample: its pathways with the highest burden and, for the linear rules (SUM, ZSUM, ZIDF), the miRNAs that contribute most to each (contribution of miRNA *m* to pathway *p* in sample *i* = $x_{im} W_{mp}$).
5. **Analyse**, if asked: groups (`--compare`), traits (`--correlate`), both with clinical covariates (`--adjust-for`), clusters (`--clusters`), and specificity (`--rewired`). For the last, the target map is randomized N times with the curveball algorithm, keeping every miRNA's number of targets and every gene's number of targeting miRNAs, the scores are recomputed, and each pathway's association with the real map is compared with its distribution over the randomized maps (as in the paper's Supplementary Note S7), together with the total number of significant pathways.

### With a target: `run`

1. **Split** the samples into 10 folds (`--folds`), stratified by outcome, all samples of a person in one fold.
2. In each training fold, for **every configuration**: pathway scores with every scale estimated on the training samples only, and ridge regression with exact **closed-form leave-one-out** estimates (the penalty is chosen by LOO error). The LOO identity makes it possible to evaluate thousands of configurations.
3. The **selected formula** is the configuration with the lowest training LOO error. The **ensemble** stacks the 200 best by non-negative least squares on their LOO predictions.
4. The held-out samples are predicted only at the end, so every reported accuracy is an out-of-sample estimate. The same folds give miRNA ridge (and, with covariates, the clinical models), so the comparison is like for like.
5. The **final model** repeats steps 2–3 on all samples. The **formula** reported for the cohort is the configuration selected most often across the training folds, refitted on all samples. The **best formula** is the configuration with the highest out-of-fold accuracy, chosen after seeing it (optimistic; a hypothesis for new data).
6. With `--repeats` > 1, steps 1–4 are repeated on new random fold splits, and every metric is reported with its spread over splits. The final model and the person-level tables come from the first split and the fit on all samples.
7. The **hybrid** is built like the ensemble, with the leave-one-out predictions of miRNA ridge (and, with covariates, of the clinical model) added to the stacked library; non-negative least squares then decides, inside each training fold, how much weight the miRNA-level model receives.

## Choosing settings

- **Sample size.** At least 30 samples and 10 per outcome group are required. Pathway selection becomes reliable with a few hundred.
- **Outcome.** Binary outcomes use the AUC; ordinal or continuous outcomes use the Spearman correlation. A survival outcome can be analysed as a binary outcome at a fixed time (for example, death within 5 years).
- **Configuration space.** More configurations do not hurt the honest estimate, because selection happens inside the training folds, but they cost time. With `fetch-resources` alone you get miRDB and TargetScan maps, GO BP, GO MF, GO CC and KEGG, and UNIFORM and CONSTRAINT weights. Adding miRTarBase (or its consensus with TarBase) and a CRISPR screen of your disease's cell type reproduces the paper's space and gave its best results.
- **Preprocessing.** Give data on one platform, normalized as that platform requires; for raw small RNA-seq counts, add `--normalize cpm`. An expression filter (`--min-expression`) mainly saves time on sequencing data with many barely detected miRNAs.
- **Platform.** Abundance values from microarrays and sequencing both work. The best scoring rule depends on the platform (SUM for serum microarrays, log-scale rules for sequencing in the paper), and miRBurden learns it.

## Interpreting the results

- **Compare the ensemble with miRNA ridge.** This is the like-for-like test: same folds, same learner, same penalty selection; the only difference is the representation. In the paper the ensemble won on average, but not everywhere (it lost slightly in dementia serum, for example). If it loses in your cohort, the pathway representation leaves out signal that individual miRNAs carry, and the hybrid shows how much the pathways add on top of the miRNAs.
- **Look at the spread.** With a few hundred samples a difference of 0.01–0.02 in AUC is within the noise of one fold split; `--preset thorough` shows whether it holds over splits.
- **The best formula is optimistic.** Its metric was computed after choosing among all configurations on the same held-out samples. Use it as a formula to test on an independent cohort. The paper shows such formulas can carry over between Alzheimer's disease cohorts.
- **Pathway associations are not mechanisms.** In the paper, almost none of thousands of pathway associations inferred through miRNA targets was stronger than with randomized target maps of the same shape. A pathway that contributes to a person's risk is a feature of the score, not evidence that the miRNAs act on that pathway.

## Python API

```python
from mirburden.data import assemble
from mirburden.resources import load_resources
from mirburden.engine import Analysis
from mirburden.report import write_all
from mirburden.model import save_model

cohort = assemble("mirna.csv", "outcome.csv", outcome_column="diagnosis", case="AD", covariates_path="covariates.csv",
                  normalize="none", min_expression=None)        # preprocessing: your choice
res = load_resources("mirburden_resources", collections=["GOBP", "KEGG"])
an = Analysis(cohort, res, preset="standard", workers=8, folds=10, dilutions=None, methods=None)   # scope
an.run_grid(); an.run_algorithm(); an.fit_final()
save_model("results/model.pkl", an)
write_all(an, "results", {})
print(an.P["miRBurden ensemble"][:5])        # out-of-fold predictions
```

Profile without an outcome:

```python
from mirburden.data import read_mirna
from mirburden.profile import Profile, compare_groups

K, canon = read_mirna("mirna.csv", normalize="none")
prof = Profile(K.index, K.columns, K.values, canon, load_resources("mirburden_resources"))
scores = prof.scores("consensus_mirtarbase_tarbase@1|GOBP|UNIFORM|SUM")["scores"]   # samples x pathways
```

## Tests

```bash
pip install ".[test]"
pytest
```

The tests check that:

- the closed-form LOO estimates equal explicit refitting;
- training features do not change when held-out people's data change (no leakage);
- stored model parameters reproduce the fitted scores on new data;
- each step equals the paper's original code;
- miRBase accessions, raw counts, repeated names, spike-ins and GMT target libraries are read correctly, and a web page served in place of a resource file is refused;
- no preprocessing is applied unless asked for, and every scope option (folds, repeats, dilutions, scoring rules, library size) is honoured and recorded;
- the pathway contributions add up exactly to the ensemble risk, for the cohort and for new samples;
- `profile` needs only the miRNA matrix, standardizes on the chosen reference, never adjusts a trait for itself, scores every configuration on request, and gives the same scores as the final model of `run` for the same configuration;
- the randomized target maps keep every miRNA's and every gene's number of links;
- the demo runs from files to report and to scored new samples.

## FAQ and troubleshooting

**"no miRNA names recognised"**: the miRNA names are not in the columns or rows of the matrix. Use names such as `hsa-miR-21-5p`; set `--orientation` if needed.

**"only N samples are in both files"**: the sample IDs of the matrix and of the outcome file must match exactly (first column of each file, or `--sample-column`).

**"target map ... only N links to the measured miRNAs"**: few of your miRNAs are in that map. Check the names (`mirburden check` prints the number of miRNAs with targets per map).

**Run time is too long**: use `--preset fast`, fewer maps (`--maps`), fewer collections, or more `--workers`.

**My matrix uses miRBase accessions (MIMAT...)**: nothing to do; they are translated (the log says how many). Accessions not in miRBase release 22 are left out.

**`fetch-resources` could not download a file**: the message gives the address; save the file from a browser into the folder it names, and run `fetch-resources` again (files already there are kept).

**My data are already log-transformed**: use `--scale log2` (values are converted back as 2^v − 1; miRBurden needs both scales).

**Can I use mouse data?** Target maps and gene sets must be in the same species and gene symbols as your miRNAs. The readers keep human entries of miRTarBase, TarBase and TargetScan. For other species, supply your own target map and GMT files.

## Citation

If you use miRBurden, please cite:

```
Kara K, Cakmak A. miRBurden: personalized microRNA pathway burden scoring. Submitted to Nucleic Acids Research (2026).
```

This entry will be updated with the journal reference once the article is published.

Also cite the resources you use: miRTarBase, TarBase, TargetScan, miRDB, MSigDB, Gene Ontology, KEGG, Reactome, gnomAD, CRISPRbrain and DepMap, and miRBase when accessions were translated.

Questions and bug reports: please open an issue in this repository.
