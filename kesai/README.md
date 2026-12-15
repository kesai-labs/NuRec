# KE:SAI reconstructions on kesai-00

One compact NuRec scene per autolabelled KE:SAI clip, as a SLURM array. Each job works on its node's local disk and
moves only the finished result folder to CephFS:

| File | What it holds |
|---|---|
| `scene.usdz` | the compact scene (`compress-usdz`, level `$LEVEL`, default 9) |
| `full.usdz` | the full scene, only with `KEEP_FULL=1` (pilot) |
| `metrics.json` | PSNR of 5 front-camera frames of the compact scene against the full scene (the compression's loss) |
| `preview.mp4` | the front camera over the whole clip, half resolution, from the compact scene |
| `timing.json` | wall time, peak GPU memory and peak RAM per stage (sampled every 5 s) |
| `parsed.yaml` | the resolved training config |
| `commits.json` | NuRec, autolabeler and py123d commits, image digests, clip |
| `log.txt` | the job's log, with training's own validation metrics |

The stages (`reconstruct_clip.sh`): NCore export of the clip's labels (`labeler nurec-export`: confident tracks only,
no two-wheelers without a rider), aux data with all CPU threads (`--parallel-mode`), training with
`configs/apps/kesai/car2sim_8cam_5lidar.yaml` (30k steps, at most 2M Gaussians; `_60k` for November's budget), compact
scene, quick check, preview.

Paths in angle brackets are yours to fill in.

## Images (built on the workstation)

```bash
cd /home/user2/code/NuRec   # branch kesai/reconstruction
source skills/nurec/scripts/nurec_dev.sh
nurec_dev bazelisk build //:load_run_image_oci //apps:load_nurec_tools_image_oci --output_groups=+tarball
```

Copy both `tarball.tar` files (paths printed by the build) to the cluster, then there:

```bash
cd <ceph>/kesai-nurec/sif
apptainer build nurec-run.sif docker-archive://nurec-run.tar
apptainer build nurec-tools.sif docker-archive://nurec-tools.tar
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

## Code (on CephFS, once)

The branches `kesai/reconstruction` (NuRec), `feat/nurec-export` (autolabeler) and `kesai/latest` (py123d) exist
only on the workstation until they are pushed.

```bash
cd <ceph>/kesai-nurec
git clone -b kesai/reconstruction https://github.com/kesai-labs/NuRec.git
git clone -b feat/nurec-export https://github.com/kesai-labs/autolabeler.git autolabeler
git clone -b kesai/latest https://github.com/kesai-labs/py123d.git
(cd autolabeler && uv sync --extra py123d --extra nurec)
```

The jobs call `autolabeler/.venv/bin/labeler` directly, so they never sync the environment at the same time.
`PY123D` goes before the autolabeler's pinned py123d until the autolabeler pins `kesai/latest`.

## Clip list

```bash
cd <ceph>/kesai-nurec/NuRec
../autolabeler/.venv/bin/python kesai/make_clip_list.py <label root> ../clips.tsv
```

`<label root>` is one autolabeler export (`<out>/<label version>-<recipe hash>`, holding `logs/<split>/<log>`). The
list is sorted longest first. `clips.skipped.tsv` names every label log left out and why: no `box_attributes.parquet`,
mean speed under 1 m/s (`--min-speed-mps`), or a camera or LiDAR without frames for over 0.5 s.

## Pilot (20 clips)

```bash
cd <ceph>/kesai-nurec/NuRec
mkdir -p logs
export CLIPS=<ceph>/kesai-nurec/clips.tsv OUT_ROOT=<ceph>/kesai-nurec/scenes SIF_DIR=<ceph>/kesai-nurec/sif \
  AUTOLABELER=<ceph>/kesai-nurec/autolabeler PY123D=<ceph>/kesai-nurec/py123d KEEP_FULL=1
DRY_RUN=1 SLURM_ARRAY_TASK_ID=0 SLURM_JOB_ID=0 SLURM_CPUS_PER_TASK=60 bash kesai/reconstruct_array.sbatch  # check
sbatch --array=0-19 kesai/reconstruct_array.sbatch
```

November's budget on the same clips, for the comparison: `CONFIG=apps/kesai/car2sim_8cam_5lidar_60k`
`OUT_ROOT=<ceph>/kesai-nurec/scenes_60k sbatch --array=0-19 kesai/reconstruct_array.sbatch`.

Colour correction (recordings before 14 Dec 2026 16:57 only; later ones are exported as stored): copy the JSON to
CephFS and add `COLOR_CORRECTION=<ceph>/kesai-nurec/safead_bgr.json`.

## Progress and failures

```bash
squeue -u $USER -n kesai-nurec                    # running and waiting tasks
ls <ceph>/kesai-nurec/scenes | wc -l              # finished clips
sacct -n -X --name=kesai-nurec -S today --format=JobID%20,State,ExitCode,Elapsed | grep -v COMPLETED
tail -50 logs/kesai-nurec_<job>_<task>.out         # the log of one task
```

A failed or preempted task leaves nothing in `scenes/`; submitting the same array again redoes exactly the missing
clips, since finished ones exit at once.

## Full run

In batches of about 200 lines as the labels arrive, e.g. `sbatch --array=20-219 kesai/reconstruct_array.sbatch`. A
new label batch gets its own clip list (`clips_<n>.tsv`) and the same `OUT_ROOT`.
