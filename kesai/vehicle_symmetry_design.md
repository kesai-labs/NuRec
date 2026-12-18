# Vehicle symmetry, soft: design (18 Dec 2026, approved by the user the same day)

## Why

Most vehicles are mirror-symmetric left to right, and the cameras see one side of most vehicles in a clip. NuRec
starts each vehicle from its LiDAR points plus their mirror image (`symmetric_axis: Y`, in the box frame), so the hidden
side starts as a copy of the seen side, colours included. After that nothing ties the two halves together: the seen
side sharpens, the hidden side gets no image to learn from and keeps or loses its starting copy. The simulator shows the
hidden side as soon as the simulated car moves sideways (a lane change, a different lane than the recording).

Goal: the hidden side of a vehicle looks like the mirror image of its seen side, while anything the cameras show as
asymmetric (number plate, a lit indicator, damage, a load) stays as the cameras show it.

Non-goals: fewer Gaussians (that is the hard version, storing half a vehicle, which the user did not choose);
pedestrians and cyclists (the deformable layer); boxes turned against the vehicle (yaw error; see "Left open").

Failure even if it runs: the seen side gets blurrier, or asymmetric details the cameras show are averaged away.

## Approaches

- **Hard**: one half per vehicle, rendered twice, mirrored. Not chosen (user, 18 Dec): it averages every asymmetry.
- **Soft, fixed partners**: pair each starting point with its mirror copy and keep the pairs. Rejected: the MCMC
  strategy reuses Gaussian rows every 100 steps (relocation writes a donor's copy into a dead Gaussian's row) and
  appends rows when it grows, so fixed pairs go stale within the first few hundred steps.
- **Soft, mirrored render**: render each vehicle mirrored and compare it with the flipped image. Rejected: a second
  render per step, about double the training time.
- **Soft, nearest mirrored neighbour (chosen)**: every 100 steps, pair each vehicle Gaussian with the Gaussian of the
  same vehicle nearest to its mirror image; between pairings, a loss pulls the pairs toward mirror images of each
  other. Cheap (one nearest-neighbour search per 100 steps) and robust to MCMC, because the pairs are found again.

## Design

A new loss `vehicle_symmetry` next to `out_of_bound` in `nurec/libs/losses/models/render_losses.py`, built the same
way: it reads the Gaussians of the rigid layers it is given (`layer_ids`, `[dynamic_rigids]`), whose positions are in
each vehicle's box frame (origin at the box centre, y across the vehicle: the axis the start already mirrors). Off
by default (weight 0) and off in our preset until the benchmark below decides.

- **Mirror plane.** y -> 2 b - y, with b the plane's offset for that vehicle, because a label box is not always centred
  on the car. b is re-estimated at each pairing as the median of (y_i + y_j) / 2 over the vehicle's pairs, starting
  from 0; two rounds of pairing and estimate.
- **Pairing**, every 100 steps (the MCMC relocation's frequency), on the step after a relocation: for each Gaussian,
  the nearest Gaussian of the same vehicle to its mirror image (`nurec.utils.knn.knn_points`, all vehicles in one call
  with per-vehicle lengths). A pair farther apart than `max_pair_distance_m` (my call: 0.1 m) is dropped: a part with
  no counterpart is not pulled across the vehicle. At every step, a pair whose current distance exceeds the limit (a
  row reused by a relocation since the pairing) is skipped.
- **Terms per pair** (i, j), each with its own weight under one outer weight: position |x_i - mirror(x_j)|; shape, the
  covariances, |S_i - M S_j M| with M the mirror matrix; opacity |a_i - a_j|; base colour (the albedo, the
  view-independent part) |c_i - c_j|. The view-dependent colour (spherical harmonics of degree 1 to 3) is left out:
  it changes with the viewing direction, and its mirror is not a plain copy.
- **Both sides pull on each other.** My call. A Gaussian the cameras see is held by the image losses, so the pull
  mostly moves the hidden one. The alternative, pulling only the less-seen side, needs a measure of how well each
  Gaussian is seen. NuRec's visibility counter only tells whether a render reached a Gaussian (I have not checked
  whether that counts occluded ones), so it is not that measure. The held-out PSNR below tells whether the seen side
  suffers.
- **Schedule.** From step 1,000 (after the first relocations, from 500) to the end, constant weight.
- Single GPU, as every KE:SAI run.

Tests, written before the code: pairs never cross vehicles, even when two boxes hold the same coordinates; an exactly
mirrored vehicle gives a loss of 0; an asymmetric pair gets gradients toward each other's mirror image; pairs farther
apart than the limit give nothing; the plane offset of a vehicle shifted 0.2 m in its box is found; a row overwritten
after the pairing is skipped; weight 0 computes nothing.

## Benchmark: decides whether it goes into our preset

On the 120 s highway clip, on the cluster: run A (the fixes of 18 Dec, no symmetry) against A plus the symmetry loss,
with one weight, set in the local smoke run so the term is about a tenth of the image loss at step 1,000.

- **Seen side**, held-out PSNR (every 10th frame, as now), overall and on the vehicle classes.
- **Hidden side**, mirror-swap PSNR: the trained scene with every vehicle mirrored about its plane (positions and
  rotations; the view-dependent colour set to 0, as the plan's ruling explains), scored by NuRec's own
  validation on the vehicle pixels of the held-out frames (planned through `mode=val` with `resume` on the run's
  checkpoint; not tried yet). In that render the
  side facing the camera is made of the hidden side's Gaussians. It assumes the real vehicle is symmetric. Plates and
  indicators lower the score of both runs the same way.
- **Rule, stated before the runs**: adopt it if mirror-swap vehicle PSNR rises by at least 1 dB and the held-out
  vehicle PSNR falls by at most 0.1 dB. The training time is reported too. Vehicle PSNR is NuRec's per-class
  `test/cpsnr/car`, `bus` and `truck`, and the rule holds for each class the clip's held-out frames show, on its own
  (fixed 18 Dec before the runs: NuRec reports no pixel counts per class, so there is no honest pooled value).

The mirror-swap score needs the run's checkpoint. The pipeline keeps only the exported scenes today, deleting the
work folder with the checkpoints (`KEEP_WORK`): the two runs keep it.

## Left open, for the builder or later

- The default weights of the four terms, from the smoke run.
- A box turned against its vehicle (yaw): a per-vehicle mirror angle, if the plane offset is not enough.
- Whether the view-dependent colour should be mirrored too.
