#!/bin/bash
# miRBurden on a cluster node (SLURM). Adjust the partition, account and file names to your site.
#SBATCH --job-name=mirburden
#SBATCH -N 1
#SBATCH -n 32
#SBATCH --time=12:00:00
#SBATCH --output=mirburden-%j.out

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mirburden run --mirna my_mirna.csv --outcome my_outcome.csv --outcome-column diagnosis --case AD \
              --covariates my_covariates.csv --resources mirburden_resources --out results_my_cohort \
              --workers "${SLURM_NTASKS:-32}"
