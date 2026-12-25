#!/usr/bin/env bash
# miRBurden on your own cohort, step by step. Edit the four file names, then run:  bash examples/run_your_cohort.sh
set -euo pipefail
MIRNA=my_mirna.csv            # samples x miRNAs (first column: sample ID)
OUTCOME=my_outcome.csv        # sample ID + outcome column
COVARIATES=my_covariates.csv  # optional: sample ID + covariates (leave empty to skip)
OUTCOME_COLUMN=diagnosis
CASE=AD                       # value of the case group (binary outcomes)
RES=mirburden_resources
OUT=results_my_cohort

# 1. resources (once): TargetScan, GO/KEGG gene sets, gnomAD constraint.
#    Add miRTarBase / TarBase tables to $RES/targets and CRISPR screens to $RES/weights/screens if you have them.
[ -d "$RES/genesets" ] || mirburden fetch-resources --dir "$RES"

COV=()
[ -n "$COVARIATES" ] && COV=(--covariates "$COVARIATES")

# 2. check the inputs
mirburden check --mirna "$MIRNA" --outcome "$OUTCOME" --outcome-column "$OUTCOME_COLUMN" --case "$CASE" "${COV[@]}" --resources "$RES"

# 3. run
mirburden run --mirna "$MIRNA" --outcome "$OUTCOME" --outcome-column "$OUTCOME_COLUMN" --case "$CASE" "${COV[@]}" \
              --resources "$RES" --out "$OUT"

echo "Report: $OUT/REPORT.md"
