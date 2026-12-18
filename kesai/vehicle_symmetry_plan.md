# Vehicle symmetry Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a soft loss that pulls each vehicle's hidden side toward the mirror image of its seen side, plus the
mirror-swap score that decides whether it goes into the KE:SAI preset.

**Architecture:** pairing maths (nearest mirrored neighbour per vehicle, per-vehicle mirror plane) in a new module
`nurec/libs/losses/models/vehicle_symmetry.py`; the loss `vehicle_symmetry` in `render_losses.py`, registered like
`out_of_bound`; the score mirrors the trained checkpoint's vehicles and runs NuRec's validation on it, as an optional
stage of `kesai/reconstruct_clip.sh`.

**Tech Stack:** PyTorch, NuRec's loss registry, `nurec.utils.knn.knn_points` (pytorch3d), Hydra presets, Bazel tests
in the dev container, bash + pytest for `kesai/`.

**Spec:** `kesai/vehicle_symmetry_design.md` (approved 18 Dec 2026).

## Global Constraints

- Branch `kesai/reconstruction` of /home/user2/code/NuRec; push to remote `kesai` only (kesai-labs/NuRec).
- Off by default and in the preset (`lambda_: 0`) until the benchmark's rule holds: mirror-swap vehicle PSNR +1 dB or
  more, held-out vehicle PSNR -0.1 dB or less.
- Vehicles only: the layer named in the loss config, `dynamic_rigids`; positions are in the box frame, y across.
- Pairing every 100 steps (MCMC relocation's frequency), pair limit 0.1 m, two rounds of plane estimate.
- Terms: position, shape (covariance), opacity, base colour (albedo); the view-dependent colour is left out.
- From step 1,000; single GPU.
- Workstation: Bazel tests as `timeout 3600 flock $L/heavy.lock flock $L/gpu.lock timeout 3000 capped --ram 20 --name
  X -- bash $S/oncoming/bazel_test.sh <target>` (L=/home/user2/code/instant-nurec-renderer/data,
  S=/home/user2/.tmp/claude-1000/s/467864543906/scratchpad), locks outside capped; smoke runs as `gpuq run --exclusive
  ... -- capped --ram 20 -- bash run.sh`; kesai tests with `/home/user2/code/autolabeler-nurec-export/.venv/bin/python
  -m pytest kesai -q -p no:cacheprovider`. Never touch the cluster: the user runs those commands.
- Code style of the repo: line length 120, ruff + mypy pass in the Bazel targets; simple, non-defensive code.

## Review Focus

1. A vehicle with one Gaussian, or none in the layer at all (all tracks pruned): pairing and loss return nothing, no
   error. Test in Task 1 and Task 2.
2. MCMC grows the layer between pairings (new rows past the paired range): indices stay valid, new rows wait for the
   next pairing. Test in Task 2.
3. A track with Gaussians only on one side farther than the limit from the plane (a trailer edge): no pairs, b stays 0.
   Test in Task 1.
4. The mirror tool on a checkpoint whose layer keys are not found (another preset, other layer name): it stops with
   the names it looked for. Test in Task 4.
5. `MIRROR_SCORE=1` with a failed mirror stage: the scene is still published, only `validation_mirror.yaml` is missing
   (the `extra` stage contract). Test in Task 4.

---

### Task 1: Mirror pairing

**Files:**
- Create: `nurec/libs/losses/models/vehicle_symmetry.py`
- Create: `nurec/libs/losses/models/vehicle_symmetry_test.py`
- Modify: `nurec/libs/losses/models/BUILD.bazel` (add the module to `pylib` srcs; a `pytest_test` named
  `vehicle_symmetry_test` with deps `:pylib`)

**Interfaces:**
- Produces:
  - `class MirrorPairs(NamedTuple): i: Tensor  # [P] int64; j: Tensor  # [P] int64; plane_offsets: Tensor  # [T] float`
  - `mirror_positions(positions: Tensor[N,3], track_ids: Tensor[N] int64, plane_offsets: Tensor[T]) -> Tensor[N,3]`:
    y -> 2 b[track] - y.
  - `mirror_pairs(positions: Tensor[N,3], track_ids: Tensor[N] int64, n_tracks: int, max_distance_m: float,
    rounds: int = 2) -> MirrorPairs`: no grad; per round, `knn_points` (K=1) of each Gaussian's mirror image against
    its own vehicle's Gaussians, one batched call with per-vehicle lengths; pairs with distance <= max_distance_m;
    b = median of (y_i + y_j) / 2 over the vehicle's pairs, 0 for a vehicle without pairs. `knn_points` returns
    squared distances.
  - `mirror_rotations_wxyz(q: Tensor[N,4]) -> Tensor[N,4]`: (w, x, y, z) -> (w, -x, y, -z).
  - `covariances(rotations_wxyz: Tensor[N,4], scales: Tensor[N,3]) -> Tensor[N,3,3]`: R diag(s^2) R^T, R from the
    normalised quaternion.

- [ ] **Step 1: Write the failing tests** (CUDA tests skip without CUDA, like the strategy tests)

```python
def test_pairs_never_cross_vehicles():  # two vehicles with the same coordinates
    pairs = mirror_pairs(pts.repeat(2, 1), torch.tensor([0] * n + [1] * n), 2, 0.1)
    assert torch.equal(track_ids[pairs.i], track_ids[pairs.j])

def test_a_mirrored_vehicle_pairs_each_point_with_its_mirror():
    # points p_k and their mirrors at the same row offset n
    assert set(zip(pairs.i.tolist(), pairs.j.tolist())) == {(k, k + n) for k in range(n)} | {(k + n, k) for k in range(n)}
    assert pairs.plane_offsets.abs().max() < 1e-6

def test_the_plane_of_a_vehicle_shifted_in_its_box_is_found():  # the mirrored cloud above, y + 0.2
    assert abs(pairs.plane_offsets[0].item() - 0.2) < 0.01

def test_points_without_a_counterpart_get_no_pair():  # vehicle 0: one point at y=1, nothing near y=-1
    assert 0 not in pairs.i.tolist() and pairs.plane_offsets[0].item() == 0.0

def test_a_vehicle_with_one_gaussian_or_none_gives_no_pairs():
    assert mirror_pairs(torch.zeros(0, 3), torch.zeros(0, dtype=torch.int64), 3, 0.1).i.numel() == 0

def test_a_mirrored_rotation_mirrors_the_covariance():
    m = torch.diag(torch.tensor([1.0, -1.0, 1.0]))
    torch.testing.assert_close(covariances(mirror_rotations_wxyz(q), s), m @ covariances(q, s) @ m)
```

- [ ] **Step 2: Run them, expect failure**

Run: the Bazel line of Global Constraints with `//nurec/libs/losses/models:vehicle_symmetry_test`
Expected: FAIL, `ModuleNotFoundError: ... vehicle_symmetry` (or the target is missing until BUILD lists it).

- [ ] **Step 3: Implement the five names above in `vehicle_symmetry.py`**

Padding for `knn_points`: sort rows by track, `lengths` = Gaussians per track, padded `[T, max_n, 3]`; map the result
back to row indices.

- [ ] **Step 4: Run them, expect PASS**, then `//nurec/libs/losses/models/...` all pass (mypy and ruff targets too).

- [ ] **Step 5: Commit** `vehicle_symmetry.py`, its test and BUILD.bazel: "losses: vehicle Gaussians paired with the
  nearest Gaussian to their mirror image, per vehicle and its own mirror plane".

### Task 2: The `vehicle_symmetry` loss

**Files:**
- Modify: `nurec/libs/losses/orchestration/config.py` (`LossItemConfig`: `max_pair_distance_m: float | None = None`,
  `pair_every: int | None = None`, under a `# Vehicle symmetry` comment)
- Modify: `nurec/libs/losses/models/render_losses.py` (class after `OutOfBoundLoss`)
- Test: `nurec/libs/losses/models/render_losses_test.py` (class `TestVehicleSymmetryLoss`)

**Interfaces:**
- Consumes: Task 1's `mirror_pairs`, `mirror_positions`, `mirror_rotations_wxyz`, `covariances`.
- Produces: `@register_loss("vehicle_symmetry") class VehicleSymmetryLoss(BaseRenderLoss)`; config keys `layer_name`,
  `max_pair_distance_m`, `pair_every`, `lambdas: {position, shape, opacity, colour}`, plus the common `fn: l1`,
  `reduce: {name: mean}`, `lambda_`, `start_step`. Loss name in logs: `vehicle_symmetry_l1_mean`.

Behaviour: `update_step_train_batch_start` stores `global_step`. `forward(results, target, model)` takes
`model.gaussians_nodes[layer_name]`; pairs again (no grad) when it has no pairs, when the layer's row count is smaller
than at pairing, or when `global_step % pair_every == 1`; rows past the paired count simply have no pair. Each step it
keeps the pairs whose current |x_i - mirror(x_j)| <= max_pair_distance_m, and returns
`apply_loss_fn(total, zeros_like(total))` with total = sum over terms of lambdas[term] * mean residual:
position |x_i - mirror(x_j)|, shape |C_i - M C_j M| (`covariances` of `get_rotations("wxyz")`, `get_scales()`),
opacity |a_i - a_j| (`get_densities()`), colour |c_i - c_j| (`features_albedo`, its first Fourier band when 3-D).
No pair left: returns None.

- [ ] **Step 1: Write the failing tests**, with a stand-in node (the accessors above, `gaussian_cuboid_ids`
  [N,1] int32, `cuboid_tracks.n_tracks`) in a `SimpleNamespace(gaussians_nodes={"dynamic_rigids": node})`:
  - `test_a_mirrored_vehicle_costs_nothing`: total == 0.
  - `test_an_asymmetric_pair_is_pulled_toward_mirror_images`: one pair, point i at y=0.5 and j at y=-0.45, colours
    0.2 and 0.8: one gradient step (`p - 0.01 * p.grad`) makes |y_i + y_j| and |c_i - c_j| smaller.
  - `test_pairs_farther_than_the_limit_cost_nothing`: returns None.
  - `test_a_row_moved_after_pairing_is_skipped`: pair at step 1, move row k by 1 m, step 2: the value equals the value
    with the pair (k, partner) removed.
  - `test_pairs_are_found_again_every_pair_every_steps`: `mirror_pairs` patched to count; steps 1..201 with
    pair_every 100: calls at steps 1, 101, 201.
  - `test_rows_added_by_growth_wait_for_the_next_pairing`: append 3 rows after pairing, step 2: no error, value
    unchanged.

- [ ] **Step 2: Run `//nurec/libs/losses/models:render_losses_test`, expect the new tests to FAIL** (`KeyError` /
  unknown loss `vehicle_symmetry`).

- [ ] **Step 3: Implement the config fields and `VehicleSymmetryLoss`.**

- [ ] **Step 4: Run `//nurec/libs/losses/...` and `//nurec/config/...`, expect PASS.**

- [ ] **Step 5: Commit**: "losses: vehicle_symmetry pulls each vehicle Gaussian toward the mirror image of its
  partner on the other side (off unless weighted)".

### Task 3: In the preset, off; weight from a smoke run

**Files:**
- Modify: `configs/apps/kesai/car2sim_8cam_5lidar.yaml` (a `loss.vehicle_symmetry` block: `fn: l1`,
  `reduce: {name: mean}`, `lambda_: 0`, `start_step: 1000`, `layer_name: dynamic_rigids`,
  `max_pair_distance_m: 0.1`, `pair_every: 100`, `lambdas: {position: 1, shape: 1, opacity: 1, colour: 1}`; header
  comment: off until the benchmark)
- Test: `kesai/presets_test.py`

- [ ] **Step 1: Failing tests**: `test_vehicle_symmetry_is_off_until_its_benchmark_decides` (`lambda_ == 0`,
  `layer_name == "dynamic_rigids"`); `test_vehicle_symmetry_can_be_switched_on_from_the_command_line` (compose with
  `loss.vehicle_symmetry.lambda_=0.1`, value 0.1).
- [ ] **Step 2: Run the kesai tests, expect the two to FAIL** (KeyError `vehicle_symmetry`).
- [ ] **Step 3: Add the preset block.** Run the kesai tests: PASS.
- [ ] **Step 4: Smoke run** (8 s clip, as `results18/smoke_vpool/run.sh`, `KEEP_WORK=1`, 1500 steps,
  `loss.vehicle_symmetry.lambda_=1`): every stage passes; from the training log, `loss/vehicle_symmetry_l1_mean` and
  `loss/rgb_*` at steps 1000-1500 and the step time against the vehicle-pool smoke run. The benchmark weight: 0.1 x
  rgb / symmetry at step 1,000, rounded to one significant digit. Keep the work folder for Task 4 (the checkpoint's
  key names).
- [ ] **Step 5: Commit** the preset, its tests, and the weight and step-time figures in the commit message: "kesai:
  the vehicle symmetry loss in the preset, off until the benchmark".

### Task 4: Mirror-swap score

**Files:**
- Modify: `nurec/libs/losses/models/vehicle_symmetry.py` (+ test file)
- Create: `kesai/mirror_vehicles.py`
- Modify: `kesai/reconstruct_clip.sh`, `kesai/reconstruct_clip_test.py`, `kesai/README.md`

**Interfaces:**
- Produces: `mirror_layer_state(state: dict[str, Tensor], layer: str, max_distance_m: float) -> dict[str, Tensor]`
  in `vehicle_symmetry.py`: the state dict with the layer's positions mirrored about each vehicle's plane (from
  `mirror_pairs`), rotations by `mirror_rotations_wxyz`, view-dependent colour (`features_specular`) set to 0, every
  other key unchanged; keys found by the suffixes `gaussians_nodes.<layer>.positions` / `.rotations` /
  `.features_specular` / `.gaussian_cuboid_ids` (exactly one match each, names from Task 3's checkpoint), else
  `KeyError` naming the suffixes looked for.
- `kesai/mirror_vehicles.py`: run by NuRec's `run-script` (no arguments: `MIRROR_IN`, `MIRROR_OUT`, `MIRROR_LAYER`,
  `MIRROR_MAX_PAIR_DISTANCE_M` from the environment): load the `.ckpt` (`weights_only=False`), replace its
  `state_dict` by `mirror_layer_state`, save.
- `reconstruct_clip.sh`, `MIRROR_SCORE=1`: after the train stage, an `extra mirror` stage: copy
  `mirror_vehicles.py` into `$W` (the container sees only the work folder and the presets), run it on the
  checkpoint `find "$W/train" -name '*.ckpt' | head -1`, then `main --config-name="$CONFIG" mode=val
  resume="$W/mirror.ckpt" out_dir="$W/mirror"` with the training's other arguments, and copy `*/val/metrics.yaml` to
  `result/validation_mirror.yaml`. `commits.json` unchanged.

- [ ] **Step 1: Failing tests**: in `vehicle_symmetry_test.py`, `test_mirror_layer_state_mirrors_only_that_layer`
  (positions about b, rotations reflected, specular 0, another layer's keys identical) and
  `test_mirror_layer_state_names_the_keys_it_could_not_find`; in `reconstruct_clip_test.py`,
  `test_mirror_score_validates_the_mirrored_checkpoint` (calls: `run-script` then `main ... mode=val
  resume=.../mirror.ckpt`; `validation_mirror.yaml` in the result), `test_without_mirror_score_nothing_is_mirrored`,
  `test_a_failed_mirror_score_costs_only_its_file` (scene published, no `validation_mirror.yaml`). The stand-in NuRec
  of the test writes a `.ckpt` file for `main mode=trainval` and a `val/metrics.yaml` for `main mode=val`.
- [ ] **Step 2: Run, expect FAIL** (Bazel target of Task 1; kesai tests).
- [ ] **Step 3: Implement** `mirror_layer_state`, `mirror_vehicles.py`, the stage, and a README paragraph under the
  oncoming experiment: what `MIRROR_SCORE=1` scores and that it needs a run image with this commit.
- [ ] **Step 4: Run, expect PASS**; then a smoke run on the 8 s clip with `MIRROR_SCORE=1`: `validation_mirror.yaml`
  exists, its vehicle-class PSNR lower than `validation.yaml`'s (a mirrored vehicle cannot beat the trained one).
- [ ] **Step 5: Commit**: "kesai: MIRROR_SCORE=1 scores the vehicles' hidden side: the trained vehicles mirrored,
  validated on the held-out frames".

## After the tasks

- Final whole-branch review (fresh reviewer), fixes as the executing skill says.
- Push to `kesai`, build the run image (Bazel under the lock pair), and give the user: image copy, two runs on the
  120 s clip from `exports_budget`, both `MIRROR_SCORE=1`, `loss.vehicle_symmetry.lambda_=0` and `=<weight of Task 3>`.
- Score with the rule of the design; write the outcome in the design note and in memory.

## Rulings against the design

- Mirror-swap sets the view-dependent colour to 0 instead of reflecting it: I found no place where NuRec turns a
  vehicle's view directions into its box frame, so a sign flip of its coefficients may be wrong. Both runs are scored
  the same way, and the loss does not train that colour either. Cost if wrong: the score misses view-dependent
  highlights on the hidden side, for both runs alike.
- The score runs inside the clip's job (`MIRROR_SCORE=1`), not later from a kept checkpoint: the checkpoint stays on
  the node's local disk and is gone after the job.
