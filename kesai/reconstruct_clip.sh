#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One autolabelled KE:SAI clip, end to end: NCore export of its label log (py123d), NuRec aux data, training,
# compact scene, a quick check, a preview. Everything happens in $WORK (the job's local disk). The result appears in
# OUT_ROOT/CLIP_ID through one mv of a finished folder, so a failed or preempted job leaves nothing there, and a
# finished clip is skipped at once. The export can run first, in a job of its own without a GPU (EXPORT_ONLY=1,
# export_array.sbatch): it hands the NCore sequence over in EXPORT_ROOT/CLIP_ID, and the reconstruction copies it.
#
# Usage: reconstruct_clip.sh CLIP_ID LABEL_LOG START_S DURATION_S OUT_ROOT
#   (one line of make_clip_list.py's list, then the output root)
# Environment:
#   RUN_NUREC    command prefix for NuRec's //:run       (cluster: apptainer run --nv ... nurec-run.sif)
#   RUN_TOOLS    command prefix for //apps:nurec_tools   (cluster: apptainer run --nv ... nurec-tools.sif)
#   RUN_EXPORT   command prefix for py123d's NCore export (cluster: py123d/.venv/bin/py123d-export-ncore)
#   RUN_PY       Python of py123d's environment (numpy, Pillow, ncore), for ego_masks.py and compare_renders.py
#   WORK         work folder on local disk; deleted at the end unless KEEP_WORK=1
#   CONFIG       NuRec preset (default apps/kesai/car2sim_8cam_5lidar)
#   THREADS      CPU threads of the aux data (default: all of this machine)
#   LEVEL        compression level of the compact scene (default 9)
#   HOLDOUT      N: keep every Nth camera frame out of the training and validate on those frames (pilot); without
#                it the validation frames (every 30th) are training frames too
#   KEEP_FULL    1: keep the full scene too, as full.usdz (pilot)
#   COLOR_CORRECTION  colour correction JSON for the export; used only for recordings before 14 Dec 2026 16:57
#   TRAIN_OVERRIDES   extra Hydra overrides of the training, space-separated
#   MEM_PROBE    command that prints the RAM in use in MiB (default: PSS of this script's process tree)
#   EXPORT_ROOT  exports handed over between the two jobs, one folder per clip (on CephFS). A clip found there, made
#                by the same py123d commit with the same arguments, is copied, not exported, and its folder is removed
#                once the scene is finished
#   EXPORT_ONLY  1: export the clip to EXPORT_ROOT and stop
#   KEEP_EXPORT  1: leave the clip's export in EXPORT_ROOT for the next variant of the scene (pilot)
#   MIRROR_SCORE 1: validate the trained model with its vehicles mirrored too, as validation_mirror.yaml (the
#                symmetry benchmark)
#   NUREC_COMMIT, KESAI_COMMIT, PY123D_COMMIT, NUREC_RUN_IMAGE, NUREC_TOOLS_IMAGE: written to commits.json
set -euo pipefail
CLIP_ID=$1 LABEL_LOG=$2 START_S=$3 DURATION_S=$4 OUT_ROOT=$5
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CONFIG=${CONFIG:-apps/kesai/car2sim_8cam_5lidar}
THREADS=${THREADS:-$(nproc)}
LEVEL=${LEVEL:-9}
CAMERAS=(ftcam_f0 ftcam_l0 ftcam_r0 ftcam_l1 ftcam_r1 ftcam_l2 ftcam_r2 ftcam_b0)
LIDARS=(lidar_top lidar_front lidar_back lidar_side_left lidar_side_right)

if [ -d "$OUT_ROOT/$CLIP_ID" ]; then
  echo "$CLIP_ID: finished already ($OUT_ROOT/$CLIP_ID)"
  exit 0
fi
read -r -a NUREC <<<"$RUN_NUREC"
read -r -a TOOLS <<<"$RUN_TOOLS"
read -r -a EXPORT <<<"$RUN_EXPORT"
read -r -a PY <<<"$RUN_PY"

# the NCore sequence of the clip, with all boxes of the label log except parked two-wheelers
COLOR=() COLOR_JSON=null COLOR_NOTE=""
if [ -n "${COLOR_CORRECTION:-}" ]; then
  if [[ "$(basename "$LABEL_LOG")" < "20261214_165700" ]]; then
    COLOR=("config.color_correction=$COLOR_CORRECTION") COLOR_JSON="\"$COLOR_CORRECTION\""
  else
    COLOR_NOTE="no colour correction: recorded from 14 Dec 2026 16:57 on (the camera image may encode differently)"
  fi
fi
list() { local IFS=,; echo "[$*]"; }
SEQ_ID=${CLIP_ID%-*}  # kesai-<log>-<start in ms>: without the clip's length
EXPORT_ARGS=(config.sequence_id="$SEQ_ID" config.start_s="$START_S" config.duration_s="$DURATION_S"
  config.cameras="$(list "${CAMERAS[@]}")" config.lidars="$(list "${LIDARS[@]}")"
  config.rolling_shutter_us=30559 "${COLOR[@]}")  # readout of our cameras
# what a handed-over export was made from: an export of other labels or code is never used
EXPORT_ID="py123d ${PY123D_COMMIT:-} log_dir=$LABEL_LOG ${EXPORT_ARGS[*]}"
STAGED=${EXPORT_ROOT:+$EXPORT_ROOT/$CLIP_ID}
staged() { [ -n "$STAGED" ] && [ "$(cat "$STAGED/export_id.txt" 2>/dev/null)" = "$EXPORT_ID" ]; }
if [ "${EXPORT_ONLY:-0}" = 1 ] && staged; then
  echo "$CLIP_ID: exported already ($STAGED)"
  exit 0
fi
# the Gaussians start from every 2nd LiDAR sweep, over 90 s from fewer: NuRec puts all of these points on the GPU,
# measured 0.6 GB per second of clip at every 2nd sweep, so 56 to 70 GB for 90 s
STEP_FRAME=$(awk -v d="$DURATION_S" 'BEGIN { s = int(d / 45); if (s * 45 < d) s++; print (s > 2 ? s : 2) }')
OVERRIDES=("model.layers.background.initialization.step_frame=$STEP_FRAME"
  "model.layers.road.initialization.step_frame=$STEP_FRAME")
# the steps and Gaussians of the preset are per 30 s: a longer clip gets those of its 30 s pieces
OVERRIDES+=("kesai_budget.scale=$(awk -v d="$DURATION_S" 'BEGIN { printf "%.2f", (d > 30 ? d / 30 : 1) }')")
read -r -a EXTRA_OVERRIDES <<<"${TRAIN_OVERRIDES:-}"
OVERRIDES+=("${EXTRA_OVERRIDES[@]}")
if [ -n "${HOLDOUT:-}" ]; then
  OVERRIDES+=("+dataset.samplers.batch_sampler.camera_frame_sampler.exclude_every_n_frames=$HOLDOUT"
    "dataset.val_camera_frame_step=$HOLDOUT")
fi
W=$WORK/$CLIP_ID
JOB=${SLURM_JOB_ID:-local}
# what this job left behind when it was preempted (a requeued job keeps its ID)
rm -rf "$W" "$OUT_ROOT/.$CLIP_ID.partial.$JOB" \
  ${EXPORT_ROOT:+"$EXPORT_ROOT/.$CLIP_ID.partial.$JOB" "$EXPORT_ROOT/.$CLIP_ID.deleting.$JOB"}
mkdir -p "$W/result"
exec 3>&1 4>&2 > >(tee -a "$W/result/log.txt") 2>&1
TEE=$!
echo "== $(date -Is) $CLIP_ID: $LABEL_LOG from $START_S s for $DURATION_S s, $CONFIG, $THREADS threads, on $(hostname)"

mem_mib() {  # RAM in use: MEM_PROBE, or the PSS of this script's process tree (RSS would count the pages that
  # processes share once per process: the training's 32 loader processes made 174 GB of a 110 GB job)
  if [ -n "${MEM_PROBE:-}" ]; then
    bash -c "$MEM_PROBE"
  else
    ps -eo pid=,ppid= | awk -v root=$$ '{p[$1]=$2} END {
      for (i in p) { j=i; while (j in p && j!=root && j>1) j=p[j]; if (j==root) print "/proc/" i "/smaps_rollup" } }' |
      xargs cat 2>/dev/null | awk '$1 == "Pss:" {s+=$2} END {print int(s/1024)}'
  fi
}
vram_mib() {  # GPU memory in use on the job's own card: nvidia-smi may list the whole node's. An export alone has none
  if [ "${EXPORT_ONLY:-0}" = 1 ]; then
    echo 0
    return
  fi
  nvidia-smi ${CUDA_VISIBLE_DEVICES:+-i "$CUDA_VISIBLE_DEVICES"} --query-gpu=memory.used \
    --format=csv,noheader,nounits | sort -n | tail -1
}
( while true; do
    echo "$(date +%s) $(vram_mib) $(mem_mib)"
    sleep 5
  done ) >> "$W/samples.txt" 2>/dev/null 3>&- 4>&- &  # appended: a handed-over export adds its own samples
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true' EXIT

stage() {  # stage NAME CMD...: run, record start and end
  local t0
  t0=$(date +%s)
  echo "== $(date -Is) $1"
  "${@:2}"
  echo "$1 $t0 $(date +%s)" >>"$W/stages.txt"
}
extra() {  # a stage whose failure costs only its own file, not the trained scene
  local failed
  set +e
  (set -e; stage "$@")
  failed=$?
  set -e
  if [ $failed != 0 ]; then
    echo "stage $1 failed"
    echo "$1" >>"$W/result/failed_stages.txt"
  fi
}

# 1) NCore sequence of the clip
publish() {  # publish FOLDER ROOT: FOLDER appears as ROOT/CLIP_ID in one step: copied next to it on the same file
  # system, then renamed; a task that loses the race against another task on the same clip drops its copy
  local partial=$2/.$CLIP_ID.partial.$JOB
  mkdir -p "$2"
  cp -r "$1" "$partial"
  if ! mv -T "$partial" "$2/$CLIP_ID"; then
    rm -rf "$partial"
    [ -d "$2/$CLIP_ID" ] || exit 1
    echo "$CLIP_ID: finished by another task meanwhile, this copy is dropped"
  fi
}
retire() {  # retire FOLDER: renamed first, then deleted, so that no half-deleted export looks like a whole one
  local gone=$EXPORT_ROOT/.$CLIP_ID.deleting.$JOB
  if mv -T "$1" "$gone" 2>/dev/null; then
    rm -rf "$gone"
  fi
}
FETCHED=0
if [ "${EXPORT_ONLY:-0}" != 1 ] && staged; then
  echo "== the export job's log ($STAGED):"
  cat "$STAGED/log.txt"
  cat "$STAGED/stages.txt" >>"$W/stages.txt"
  cat "$STAGED/samples.txt" >>"$W/samples.txt"
  stage fetch cp -r "$STAGED/ncore" "$W/ncore"
  FETCHED=1
else
  if [ "${EXPORT_ONLY:-0}" != 1 ] && [ -n "$STAGED" ]; then
    echo "== no export of this clip, these labels and this py123d in $EXPORT_ROOT: exporting here, with the GPU idle"
  fi
  if [ -n "$COLOR_NOTE" ]; then
    echo "$COLOR_NOTE"
  fi
  stage export "${EXPORT[@]}" log_dir="$LABEL_LOG" output_dir="$W/ncore" "${EXPORT_ARGS[@]}"
fi
if [ "${EXPORT_ONLY:-0}" = 1 ]; then  # the export, with its timing and log, for the reconstruction on a GPU node
  kill $SAMPLER 2>/dev/null || true
  mkdir "$W/export"
  mv "$W/ncore" "$W/stages.txt" "$W/samples.txt" "$W/export/"
  echo "$EXPORT_ID" >"$W/export/export_id.txt"
  echo "== $(date -Is) exported: $(du -sh "$W/export/ncore" | cut -f1)"
  exec >&3 2>&4  # the log ends here: tee writes its last lines before the copy
  wait "$TEE"
  cp "$W/result/log.txt" "$W/export/"
  if [ -d "$STAGED" ]; then
    retire "$STAGED"  # an export of other labels or code
  fi
  publish "$W/export" "$EXPORT_ROOT"
  if [ "${KEEP_WORK:-0}" != 1 ]; then
    rm -rf "$W"
  fi
  exit 0
fi
SEQ_DIR=$W/ncore/$SEQ_ID
SEQ_JSON=$SEQ_DIR/$SEQ_ID.json

# 2) aux data: camera segmentation, ego masks, LiDAR segmentation of all 5 LiDARs, spread over $THREADS threads
aux() {
  "${TOOLS[@]}" ncore-aux-data --dataset-path="$SEQ_JSON" --output-dir="$SEQ_DIR" \
    "${CAMERAS[@]/#/--camera-id=}" "${LIDARS[@]/#/--lidar-id=}" --parallel-mode --num-threads "$THREADS" --store-meta
}
stage aux aux
echo "aux archives: $(cd "$SEQ_DIR" && ls ./*.aux.*.zarr.itar | tr '\n' ' ')"

# our own car in each camera, left out of the training (NuRec's own estimate finds only the front camera's hood)
stage ego_masks "${PY[@]}" "$HERE/ego_masks.py" "$SEQ_DIR" "$W/ego_masks" "${CAMERAS[@]}"
MASKS=$(for c in "${CAMERAS[@]}"; do printf '%s:%s,' "$c" "$W/ego_masks/$c.png"; done)

# 3) training, then validation against the recorded images (trainval: "train" alone never validates)
RUN_ARGS=(dataset.path="$SEQ_JSON" logger.run_id="$CLIP_ID" "++dataset.camera_mask_overrides={${MASKS%,}}"
  "${OVERRIDES[@]}")
TRAIN_ARGS=(out_dir="$W/train" mode=trainval "${RUN_ARGS[@]}")
stage train "${NUREC[@]}" main --config-name="$CONFIG" "${TRAIN_ARGS[@]}"
FULL=$(find "$W/train" -name last.usdz | head -1)
cp "$(find "$W/train" -path '*/val/metrics.yaml' | head -1)" "$W/result/validation.yaml"
"${NUREC[@]}" export-parsed-config --config-name="$CONFIG" --output "$W/result/parsed.yaml" -- "${TRAIN_ARGS[@]}"

# 4) compact scene
stage compact "${NUREC[@]}" compress-usdz --input "$FULL" --output "$W/result/scene.usdz" --level "$LEVEL"

# 5) loss of the compression: PSNR between the compact and the full scene on 5 frames of the front camera
STEP=$(awk -v d="$DURATION_S" 'BEGIN { print int(d * 2) }')  # 10 Hz cameras: 5 frames over the clip
check() {
  for s in full:"$FULL" compact:"$W/result/scene.usdz"; do
    "${NUREC[@]}" render --artifact-path "${s#*:}" --output-dir "$W/check/${s%%:*}" --camera-id ftcam_f0 \
      --frame-step "$STEP" --replicate-training-views --image-format png
  done
  "${PY[@]}" "$HERE/compare_renders.py" "$W/check/compact" "$W/check/full" "$W/result/compression.json"
}
extra check check

# 6) preview: the front camera over the whole clip, half resolution, from the compact scene
preview() {
  "${NUREC[@]}" render --artifact-path "$W/result/scene.usdz" --output-dir "$W/preview" --camera-id ftcam_f0 \
    --image-scale 0.5 --image-format jpeg --export-video --video-fps 10
  cp "$(find "$W/preview" -name '*.mp4' | head -1)" "$W/result/preview.mp4"
}
extra preview preview

# 7) MIRROR_SCORE=1: the vehicles' hidden side (kesai/vehicle_symmetry_design.md). The trained vehicles mirrored about
# their planes, then the training's validation of the mirrored model: a vehicle whose hidden side is its seen side's
# mirror image scores as well as before. The tool runs in NuRec's container, which sees only the work folder of ours
# and none of our variables, and run-script passes no arguments: they go next to it, in mirror_vehicles.json. Layer and
# pair limit as the preset's loss.vehicle_symmetry
mirror() {
  cp "$HERE/mirror_vehicles.py" "$W/mirror_vehicles.py"
  printf '{"input": "%s", "output": "%s", "layer": "dynamic_rigids", "max_pair_distance_m": 0.1}\n' \
    "$(find "$W/train" -name last.ckpt | head -1)" "$W/mirror.ckpt" >"$W/mirror_vehicles.json"
  "${NUREC[@]}" run-script "$W/mirror_vehicles.py"
  "${NUREC[@]}" main --config-name="$CONFIG" out_dir="$W/mirror" mode=val resume="$W/mirror.ckpt" "${RUN_ARGS[@]}"
  cp "$(find "$W/mirror" -path '*/val/metrics.yaml' | head -1)" "$W/result/validation_mirror.yaml"
}
[ "${MIRROR_SCORE:-0}" != 1 ] || extra mirror mirror

if [ "${KEEP_FULL:-0}" = 1 ]; then
  cp "$FULL" "$W/result/full.usdz"
fi
kill $SAMPLER 2>/dev/null || true
awk 'NR == FNR { t[NR] = $1; v[NR] = $2; m[NR] = $3; n = NR; next }
     { pv = 0; pm = 0; for (i = 1; i <= n; i++) if (t[i] >= $2 && t[i] <= $3) { if (v[i] > pv) pv = v[i]; if (m[i] > pm) pm = m[i] }
       printf "%s\"%s\": {\"seconds\": %d, \"peak_vram_mib\": %d, \"peak_ram_mib\": %d}", (FNR > 1 ? ",\n  " : "{\n  "), $1, $3 - $2, pv, pm }
     END { print "\n}" }' "$W/samples.txt" "$W/stages.txt" >"$W/result/timing.json"
cat >"$W/result/commits.json" <<EOF
{
  "nurec": "${NUREC_COMMIT:-}",
  "kesai": "${KESAI_COMMIT:-}",
  "py123d": "${PY123D_COMMIT:-}",
  "nurec_run_image": "${NUREC_RUN_IMAGE:-}",
  "nurec_tools_image": "${NUREC_TOOLS_IMAGE:-}",
  "config": "$CONFIG",
  "compression_level": $LEVEL,
  "color_correction": $COLOR_JSON,
  "holdout": ${HOLDOUT:-null},
  "label_log": "$LABEL_LOG",
  "start_s": $START_S,
  "duration_s": $DURATION_S
}
EOF
echo "== $(date -Is) done: $(du -sh "$W/result/scene.usdz" | cut -f1) scene; work folder $(du -sh "$W" | cut -f1)"
cat "$W/result/timing.json"

publish "$W/result" "$OUT_ROOT"
if [ $FETCHED = 1 ] && [ "${KEEP_EXPORT:-0}" != 1 ]; then
  retire "$STAGED"  # the scene is made: its export is not needed any more
fi
if [ "${KEEP_WORK:-0}" != 1 ]; then
  rm -rf "$W"
fi
