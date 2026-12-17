#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The NCore exports of a reconstruction array, in jobs without a GPU (8 CPUs of any node of the partition): task i
# exports line i + 1 of the clip list to EXPORT_ROOT/<clip> (reconstruct_clip.sh with EXPORT_ONLY=1). Task i of the
# reconstruction array waits for it and copies it from there, so no GPU waits through the export (22 min of a 120 s
# clip's 94). See kesai/README.md.
#   EXPORTS=$(sbatch --parsable --array=0-19 kesai/export_array.sbatch)
#   sbatch --array=0-19 --dependency=aftercorr:$EXPORTS --kill-on-invalid-dep=yes kesai/reconstruct_array.sbatch
# Settings: those of reconstruct_array.sbatch, from the environment, and EXPORT_ROOT.
#SBATCH --job-name=kesai-export
#SBATCH --partition=low
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
: "${EXPORT_ROOT:?}"
export EXPORT_ONLY=1
exec bash "${SLURM_SUBMIT_DIR:-$(pwd)}/kesai/reconstruct_array.sbatch"
