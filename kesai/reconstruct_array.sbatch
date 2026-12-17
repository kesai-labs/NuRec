#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# KE:SAI reconstructions on kesai-00 as a SLURM array: task i reconstructs line i + 1 of the clip list
# (make_clip_list.py, longest clips first) with reconstruct_clip.sh, on the node's local disk. See kesai/README.md.
#   sbatch --array=0-19 kesai/reconstruct_array.sbatch            # the pilot: the first 20 lines
# With the exports done before, on CPU nodes (export_array.sbatch), each task waits for its own clip's export:
#   EXPORTS=$(sbatch --parsable --array=0-19 kesai/export_array.sbatch)
#   sbatch --array=0-19 --dependency=aftercorr:$EXPORTS --kill-on-invalid-dep=yes kesai/reconstruct_array.sbatch
# Settings come from the environment, which sbatch passes on:
#   CLIPS        the clip list (TSV)
#   OUT_ROOT     results on CephFS, one folder per clip
#   SIF_DIR      nurec-run.sif, nurec-tools.sif, their *.sha256, nurec-commit.txt and torch/ (README, "Images")
#   PY123D       py123d checkout with its environment synced (README, "Code")
#   NODE_TMP     the node's local disk (default /tmp); the task works in $NODE_TMP/kesai-nurec-<job id>
#   EXPORT_ROOT  the exports of export_array.sbatch (reconstruct_clip.sh)
#   DRY_RUN=1    print the command of the task instead of running it
#   and everything reconstruct_clip.sh reads (CONFIG, LEVEL, HOLDOUT, KEEP_FULL, COLOR_CORRECTION, ...).
#SBATCH --job-name=kesai-nurec
#SBATCH --partition=low
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=60
#SBATCH --mem=110G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
: "${CLIPS:?}" "${OUT_ROOT:?}" "${SIF_DIR:?}" "${PY123D:?}"
HERE=${SLURM_SUBMIT_DIR:-$(pwd)}/kesai
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$CLIPS")
if [ -z "$LINE" ]; then
  echo "no line $((SLURM_ARRAY_TASK_ID + 1)) in $CLIPS"
  exit 0
fi
read -r CLIP_ID LABEL_LOG START_S DURATION_S <<<"$LINE"
if [ -d "$OUT_ROOT/$CLIP_ID" ]; then
  echo "$CLIP_ID: finished already"
  exit 0
fi
# NuRec builds torchmetrics' LPIPS at every training start, which downloads AlexNet unless it finds it here
export TORCH_HOME=$SIF_DIR/torch
if [ ! -f "$TORCH_HOME/hub/checkpoints/alexnet-owt-7be5be79.pth" ]; then
  echo "no AlexNet weights in $TORCH_HOME (kesai/README.md, Images)"
  exit 1
fi
if [ "${DRY_RUN:-0}" != 1 ]; then
  sleep $((SLURM_ARRAY_TASK_ID % 25 * 10))  # staggered starts: 25 jobs starting at once hung a node before
fi

NODE_TMP=${NODE_TMP:-/tmp}
export WORK=$NODE_TMP/kesai-nurec-$SLURM_JOB_ID  # never from the environment: it is deleted at the end
# one LiDAR worker of the aux data takes up to 2.2 GB of RAM: 40 of them fit in --mem, 60 do not
export THREADS=${THREADS:-$((SLURM_CPUS_PER_TASK < 40 ? SLURM_CPUS_PER_TASK : 40))}
# NuRec starts 6 times per clip, all in one container: each new mount of the image starts with an empty file cache,
# 4 s per start on the cluster. The name is new after a requeue: a killed job's instance may still be registered
INSTANCE=kesai-nurec-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}
# --pwd: NuRec's configs open their sensor tables relative to this folder
export RUN_NUREC="apptainer run --pwd /app/run.runfiles/_main instance://$INSTANCE"
export RUN_TOOLS="apptainer run --nv --bind $WORK $SIF_DIR/nurec-tools.sif"
unset PYTHONPATH  # from the submitting shell; it comes before py123d's environment, and before the images' packages
export RUN_EXPORT="$PY123D/.venv/bin/py123d-export-ncore"
export RUN_PY="$PY123D/.venv/bin/python"
# assigned before they are exported: a missing file or checkout stops the task here
NUREC_COMMIT=$(cat "$SIF_DIR/nurec-commit.txt")
NUREC_RUN_IMAGE=$(cut -d' ' -f1 "$SIF_DIR/nurec-run.sif.sha256")
NUREC_TOOLS_IMAGE=$(cut -d' ' -f1 "$SIF_DIR/nurec-tools.sif.sha256")
PY123D_COMMIT=$(git -C "$PY123D" rev-parse HEAD)
KESAI_COMMIT=$(git -C "$HERE" rev-parse HEAD)  # the scripts and the presets; NUREC_COMMIT is the image's code
export NUREC_COMMIT NUREC_RUN_IMAGE NUREC_TOOLS_IMAGE PY123D_COMMIT KESAI_COMMIT
CMD=("$HERE/reconstruct_clip.sh" "$CLIP_ID" "$LABEL_LOG" "$START_S" "$DURATION_S" "$OUT_ROOT")
if [ "${DRY_RUN:-0}" = 1 ]; then
  env | grep -E '^(WORK|THREADS|TORCH_HOME|RUN_[A-Z]+|EXPORT_[A-Z]+|[A-Z0-9_]+_(COMMIT|IMAGE))=' | sort
  echo "${CMD[*]}"
  exit 0
fi
# a killed job cannot clean up: remove the folders of my jobs that SLURM no longer knows
if LIVE=$(squeue -h -u "$(id -un)" -o %A); then
  for d in "$NODE_TMP"/kesai-nurec-*; do
    if [ -O "$d" ] && ! grep -qx "${d##*-}" <<<"$LIVE"; then
      rm -rf "$d"
    fi
  done
fi
trap 'rm -rf "$WORK"' EXIT  # the node's disk is free again also after a failure; the log is in the SLURM output
if [ "${EXPORT_ONLY:-0}" != 1 ]; then
  mkdir -p "$WORK"
  # the presets come from this checkout, like the scripts: the image holds those of the commit it was built from
  PRESETS=/app/run.runfiles/_main/configs/apps/kesai
  apptainer instance start --nv --bind "$WORK" --bind "$TORCH_HOME" \
    --bind "${SLURM_SUBMIT_DIR:-$(pwd)}/configs/apps/kesai:$PRESETS:ro" "$SIF_DIR/nurec-run.sif" "$INSTANCE"
  trap 'apptainer instance stop "$INSTANCE" >/dev/null 2>&1 || true; rm -rf "$WORK"' EXIT
fi
"${CMD[@]}"
