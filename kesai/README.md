# KE:SAI reconstructions on kesai-00

One compact NuRec scene per autolabelled KE:SAI clip, as a SLURM array. Each job works on its node's local disk and
moves only the finished result folder to CephFS:

| File | What it holds |
|---|---|
| `scene.usdz` | the compact scene (`compress-usdz`, level `$LEVEL`, default 9) |
| `full.usdz` | the full scene, only with `KEEP_FULL=1` (pilot) |
| `validation.yaml` | NuRec's validation against the recorded images: PSNR per camera and class. On frames kept out of the training with `HOLDOUT=N` (pilot); otherwise on every 30th frame, which the training has seen too |
| `compression.json` | PSNR of 5 front-camera frames of the compact scene against the full scene: the compression's loss, not the scene's quality |
| `preview.mp4` | the front camera over the whole clip, half resolution, from the compact scene |
| `timing.json` | wall time, peak GPU memory and peak RAM per stage (sampled every 5 s; RAM as PSS, which counts the pages that processes share once). `export` is the export job's, `fetch` the copy of its result to the GPU node |
| `parsed.yaml` | the resolved training config |
| `commits.json` | NuRec commit of the images, commit of the checkout (`kesai`: these scripts and the presets), py123d commit, image digests, label log (its folder names the autolabeler's recipe), clip, compression level, colour correction, hold-out |
| `failed_stages.txt` | only if the compression check or the preview failed; the scene itself is complete |
| `log.txt` | the job's log |

The labels are 123D logs from the autolabeler, written without the tracks it is not confident in: whole recordings
from `labeler longlog`, stitched with `--confident-only` (the pilot's labels), or single logs from `labeler export
--confident-only`. The stages (`reconstruct_clip.sh`): NCore export of the label log (`py123d-export-ncore`, which
leaves out parked two-wheelers: NuRec treats every two-wheeler as moving), aux data with all CPU threads
(`--parallel-mode`), training with `configs/apps/kesai/car2sim_8cam_5lidar.yaml` (30k steps and at most 2M Gaussians per
30 s of clip, so a 120 s clip gets 120k and 8M; `_60k` for November's budget; clips over 60 s need a run image built
from e21902a or later: its road start no longer compares every road point with every ego pose at once, 214 GiB for
120 s, and a vehicle seen in every sweep of a long clip keeps its starting points; the presets from df230c6 on name
the vehicle symmetry loss, so a job submitted from such a checkout needs a run image built from 81ce2ef or later, or it
stops when its training starts),
compact scene, quick check, preview. The export needs no GPU, so it runs first, as an array of its own that asks for no
GPU (`export_array.sbatch`, 8 CPUs and 16 GB per clip, on any node of the partition). Each clip waits in `EXPORT_ROOT`
until its reconstruction task copies it to its node; it is removed there once the scene is finished (`KEEP_EXPORT=1`
keeps it for the next variant). An export made from other labels or another py123d commit is never used: it is exported
again. The export's log ends with its size (`exported: ...`). Without a waiting export the reconstruction exports the
clip itself. NuRec's six starts per clip share one Apptainer instance.

Paths in angle brackets are yours to fill in.

## Images (built on the workstation)

```bash
cd /home/user2/code/NuRec   # branch kesai/reconstruction
source skills/nurec/scripts/nurec_dev.sh
nurec_dev bazelisk build //:load_run_image_oci //apps:load_nurec_tools_image_oci --output_groups=+tarball
```

Both files are called `tarball.tar`. Copy them to the cluster as `nurec-run.tar` (from `bazel-bin/load_run_image_oci/`)
and `nurec-tools.tar` (from `bazel-bin/apps/load_nurec_tools_image_oci/`), then there:

```bash
cd <ceph>/kesai-nurec/sif
apptainer build nurec-run.sif docker-archive://nurec-run.tar
# the login node kills mksquashfs on the 13.6 GB tools image (18 Dec): it is built on a node of the partition
srun --partition=low --cpus-per-task=8 --mem=64G --time=01:30:00 --job-name=kesai-sif bash -c \
  'APPTAINER_TMPDIR=/tmp/kesai-sif-$SLURM_JOB_ID; mkdir -p $APPTAINER_TMPDIR; export APPTAINER_TMPDIR
   apptainer build nurec-tools.sif docker-archive://nurec-tools.tar; rm -rf $APPTAINER_TMPDIR'
sha256sum nurec-run.sif > nurec-run.sif.sha256
sha256sum nurec-tools.sif > nurec-tools.sif.sha256
echo <NuRec commit the images were built from> > nurec-commit.txt
rm nurec-run.tar nurec-tools.tar
mkdir -p torch/hub/checkpoints
curl -L -o torch/hub/checkpoints/alexnet-owt-7be5be79.pth \
  https://download.pytorch.org/models/alexnet-owt-7be5be79.pth
```

The last step: NuRec builds the LPIPS metric at every training start, also when it is switched off, and that loads
AlexNet. With the file here no job downloads anything. The segmentation weights are inside the tools image.

Check the tools image on a GPU node. It needs the driver's video library (`libnvidia-encode.so.1`), which `--nv` brings
in, and prints its help if it finds it:

```bash
srun -p low --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:10:00 \
  apptainer run --nv <ceph>/kesai-nurec/sif/nurec-tools.sif ncore-aux-data --help | head -5
```

## Code (on CephFS, once)

py123d's `kesai/latest` is the union of our open py123d branches and stays off GitHub, so it comes as a file. On the
workstation:

```bash
git -C /home/user2/code/py123d-latest bundle create /home/user2/data/py123d-latest.bundle kesai/latest
```

Copy the file to `<ceph>/kesai-nurec/`, then on the cluster:

```bash
cd <ceph>/kesai-nurec
git clone -b kesai/reconstruction https://github.com/kesai-labs/NuRec.git
git clone -b kesai/latest py123d-latest.bundle py123d
(cd py123d && uv venv --python 3.12 && uv pip install -e ".[ncore]")
```

The jobs call `py123d/.venv/bin/py123d-export-ncore` directly, so they never sync the environment at the same time. They
do not need the autolabeler, only its label logs.

## Clip list

```bash
cd <ceph>/kesai-nurec/NuRec
../py123d/.venv/bin/python kesai/make_clip_list.py <label root> ../clips.tsv
```

`<label root>` is one `labeler export --confident-only` (`<out>/<label version>-<recipe hash>_confident`, holding
`logs/<split>/<log>`). What is labelled of a log is cut evenly into clips of about 60 s (`--clip-s`); anything up to 90 s
stays whole. The list is sorted longest first. `clips.skipped.tsv` names everything left out and why: labels without
`box_attributes.parquet` or its `confident` column, labels that still hold unconfident tracks, a mean speed under 1 m/s
(`--min-speed-mps`), or a camera or LiDAR without frames for over 0.5 s.

A new label version needs a new `OUT_ROOT`: a clip whose folder exists there counts as finished, whatever its labels.

## Pilot (about 20 clips)

Clips of about 30, 60 and 120 s, 7 each, drawn at random but the same on every call:

```bash
cd <ceph>/kesai-nurec/NuRec
mkdir -p logs
for s in 30 60 120; do
  ../py123d/.venv/bin/python kesai/make_clip_list.py <label root> ../pilot_$s.tsv --clip-s $s >&2
  shuf -n 7 --random-source=<(yes) ../pilot_$s.tsv
done | sort -u > ../pilot.tsv
wc -l ../pilot.tsv
```

Then one task alone, as the first real test of the images and of the memory of 40 LiDAR workers:

```bash
export CLIPS=<ceph>/kesai-nurec/pilot.tsv OUT_ROOT=<ceph>/kesai-nurec/pilot_30k SIF_DIR=<ceph>/kesai-nurec/sif \
  PY123D=<ceph>/kesai-nurec/py123d EXPORT_ROOT=<ceph>/kesai-nurec/exports KEEP_FULL=1 HOLDOUT=10 KEEP_EXPORT=1
export TRAIN_OVERRIDES="dataset.n_val_image_resolution.subsample=1"   # validate on full-resolution images
DRY_RUN=1 SLURM_ARRAY_TASK_ID=0 SLURM_JOB_ID=0 SLURM_CPUS_PER_TASK=60 bash kesai/reconstruct_array.sbatch  # check
EXPORTS=$(sbatch --parsable --array=0 kesai/export_array.sbatch)
sbatch --array=0 --dependency=aftercorr:$EXPORTS --kill-on-invalid-dep=yes kesai/reconstruct_array.sbatch
sacct --name=kesai-export,kesai-nurec -S today --format=JobID%20,JobName,State,Elapsed,MaxRSS   # once it has ended
```

If it finished, the rest, the same clips with November's budget (60k steps and 3M Gaussians per 30 s), and that budget with
November's full-resolution training: random 960x540 crops of the 1920x1080 images, where the preset trains on whole
images at half resolution. November's best scenes used both, but neither was measured on its own.

```bash
LAST=$(($(wc -l < $CLIPS) - 1))
EXPORTS=$(sbatch --parsable --array=0-$LAST kesai/export_array.sbatch)   # task 0: finished already, exits at once
AFTER="--dependency=aftercorr:$EXPORTS --kill-on-invalid-dep=yes"
sbatch --array=1-$LAST $AFTER kesai/reconstruct_array.sbatch
export CONFIG=apps/kesai/car2sim_8cam_5lidar_60k OUT_ROOT=<ceph>/kesai-nurec/pilot_60k
sbatch --array=0-$LAST $AFTER kesai/reconstruct_array.sbatch
C=dataset.samplers.batch_sampler.camera_pixel_sampler
export OUT_ROOT=<ceph>/kesai-nurec/pilot_60k_fullres TRAIN_OVERRIDES="$TRAIN_OVERRIDES $C.crop_type=random_crop \
$C.crop_ratio=0.5 $C.resolution.subsample=1 model.renderer.max_camera_tensor_cache_entries=262144"
sbatch --array=0-$LAST $AFTER kesai/reconstruct_array.sbatch
unset CONFIG HOLDOUT KEEP_FULL KEEP_EXPORT TRAIN_OVERRIDES   # before the full run
rm -rf <ceph>/kesai-nurec/exports   # once all three have finished
```

`HOLDOUT=10` keeps every 10th camera frame out of the training, so `validation.yaml` compares the three, and the clip
lengths, on frames none has seen.

Oncoming traffic (experiment, off in the presets): `dataset.oncoming_tracks` leaves the tracks driving against us on
another carriageway out of the scene, and their pixels and LiDAR points out of the training and the validation. A track
counts when, over its poses, it heads at least `min_heading_deg` away from us and keeps at least `min_lateral_offset_m`
to our side (median of each). On the 120 s highway clip 135 and 6 m take the 81 tracks of the other carriageway
(12.9-24.5 m to our left) and none of ours (at most 8.6 m); oncoming cars in the next lane of a town street (3-4 m)
stay. Its pixels leave the score, so the baseline is the same training with `score_only: true`, which leaves out only
the same pixels of the held-out frames. The option needs a run image built from 50f171e or later (in a `SIF_DIR` of its
own):

```bash
O="dataset.oncoming_tracks={min_heading_deg:135,min_lateral_offset_m:6,score_only:true}"   # baseline
export OUT_ROOT=<ceph>/kesai-nurec/pilot_oncoming_scored TRAIN_OVERRIDES="$TRAIN_OVERRIDES $O"
sbatch --array=0 kesai/reconstruct_array.sbatch
export OUT_ROOT=<ceph>/kesai-nurec/pilot_oncoming_out TRAIN_OVERRIDES="${TRAIN_OVERRIDES/score_only:true/score_only:false}"
sbatch --array=0 kesai/reconstruct_array.sbatch
```

Vehicle symmetry (experiment, off in the presets; `kesai/vehicle_symmetry_design.md`): `loss.vehicle_symmetry` pulls
each vehicle Gaussian toward the mirror image of its partner on the other side of the vehicle. Its benchmark is the
120 s clip trained with weight 0 and with weight 0.01, both with `MIRROR_SCORE=1`. That adds a stage after the preview:
the trained vehicles are mirrored about their planes (`kesai/mirror_vehicles.py`, in NuRec's environment) and the
training's validation runs again on the mirrored model, as `validation_mirror.yaml`. Each vehicle then shows its other
side where the cameras saw it, so the score drops less for a vehicle whose two sides match. The loss goes in when,
from weight 0 to weight 0.01, each vehicle class in the files (`test/cpsnr/car`, `bus`, `truck`) rises by 1 dB or more
in `validation_mirror.yaml` and falls by 0.1 dB at most in `validation.yaml`. Both need a run image built from the commit that added
`kesai/mirror_vehicles.py` or later (`git log -1 --format=%h -- kesai/mirror_vehicles.py`). A job reads the presets
of the checkout it was submitted from when its training starts, so jobs on older images keep their checkout and these
two runs get one of their own. Both are run A of 18 Dec (task 0 of the pilot list, the 120 s clip, held-out frames,
oncoming tracks out of the score only), set in full so that nothing left in the shell changes them:

```bash
git -C <ceph>/kesai-nurec/NuRec fetch && git -C <ceph>/kesai-nurec/NuRec worktree add ../NuRec_symmetry <commit>
cd <ceph>/kesai-nurec/NuRec_symmetry
export CLIPS=<ceph>/kesai-nurec/pilot.tsv SIF_DIR=<ceph>/kesai-nurec/sif_<commit> PY123D=<ceph>/kesai-nurec/py123d \
  EXPORT_ROOT=<ceph>/kesai-nurec/exports_budget HOLDOUT=10 KEEP_EXPORT=1 MIRROR_SCORE=1 \
  COLOR_CORRECTION=<ceph>/kesai-nurec/kesai_color_corrections.json
unset KEEP_FULL CONFIG
O="dataset.oncoming_tracks={min_heading_deg:135,min_lateral_offset_m:6,score_only:true}"
A="dataset.n_val_image_resolution.subsample=1 $O"
export OUT_ROOT=<ceph>/kesai-nurec/pilot_symmetry_off TRAIN_OVERRIDES="$A"
sbatch --array=0 kesai/reconstruct_array.sbatch
export OUT_ROOT=<ceph>/kesai-nurec/pilot_symmetry_on TRAIN_OVERRIDES="$A loss.vehicle_symmetry.lambda_=0.01"
sbatch --array=0 kesai/reconstruct_array.sbatch
```

Colour correction (recordings before 14 Dec 2026 16:57 only; later ones are exported as stored): py123d holds the method
and the JSON all values of our cameras (matrix, brightness and black offset). Copy
`/home/user2/data/color_comparison/loading_test/matrices/kesai_color_corrections.json` from the workstation to CephFS and
add `COLOR_CORRECTION=<ceph>/kesai-nurec/kesai_color_corrections.json`. A file without brightness and black offset
(`safead_bgr.json`) gives images that are too dark, without an error.

## Progress and failures

```bash
squeue -u $USER -n kesai-export,kesai-nurec        # running and waiting tasks
ls <ceph>/kesai-nurec/scenes | wc -l              # finished clips
sacct -n -X --name=kesai-export,kesai-nurec -S today --format=JobID%20,JobName,State,ExitCode,Elapsed | grep -v COMPLETED
tail -50 logs/kesai-nurec_<job>_<task>.out         # the log of one task (kesai-export_... for its export)
```

The scenes render cameras, not LiDAR: NuRec needs a sweep that keeps the rays without a return to render a LiDAR of its
own, and our logs have none.

A failed task leaves nothing in `OUT_ROOT`; a failed export cancels its reconstruction task. Once no task of the arrays
runs any more, submit the same two arrays again: they redo exactly the missing clips, since finished ones exit at once
and exported ones are not exported again. Earlier, they would start the running clips a second time.

```bash
ls <ceph>/kesai-nurec/scenes/*/failed_stages.txt     # scenes without their compression check or preview
rm -rf <ceph>/kesai-nurec/scenes/.*.partial.* <ceph>/kesai-nurec/exports/.*.partial.*  # copies of cancelled tasks;
                                                     # only while no task runs
ls <ceph>/kesai-nurec/exports                         # exports not removed yet: scene not finished, or its task
                                                     # cancelled right after finishing it
```

## Full run

With `CLIPS=<ceph>/kesai-nurec/clips.tsv`, `OUT_ROOT=<ceph>/kesai-nurec/scenes` and
`EXPORT_ROOT=<ceph>/kesai-nurec/exports`, in batches of about 200 lines as the labels arrive:

```bash
EXPORTS=$(sbatch --parsable --array=0-199 kesai/export_array.sbatch)
sbatch --array=0-199 --dependency=aftercorr:$EXPORTS --kill-on-invalid-dep=yes kesai/reconstruct_array.sbatch
```

A new batch of recordings gets its own clip list (`clips_<n>.tsv`) and the same `OUT_ROOT` and `EXPORT_ROOT`.
