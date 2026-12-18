# SPDX-License-Identifier: Apache-2.0
"""A training checkpoint with its vehicles mirrored about their planes, for reconstruct_clip.sh's MIRROR_SCORE.

Run by NuRec's run-script, which passes no arguments, in a container that gets none of the job's variables: input
(the checkpoint), output, layer and max_pair_distance_m come from mirror_vehicles.json next to this file. The layer is
paired on the GPU (the pairing compares every two Gaussians of a vehicle); every other entry of the checkpoint stays
as it was.
"""

import json

from pathlib import Path

import torch

from nurec.libs.losses.models.vehicle_symmetry import mirror_layer_state


args = json.loads(Path(__file__).with_suffix(".json").read_text())
layer = args["layer"]
checkpoint = torch.load(args["input"], map_location="cpu", weights_only=False)
state = checkpoint["state_dict"]
on_gpu = {k: v.cuda() for k, v in state.items() if f"gaussians_nodes.{layer}." in k and isinstance(v, torch.Tensor)}
mirrored = mirror_layer_state(on_gpu, layer, args["max_pair_distance_m"])
checkpoint["state_dict"] = {**state, **{k: v.cpu() for k, v in mirrored.items()}}
torch.save(checkpoint, args["output"])
n = sum(len(v) for k, v in mirrored.items() if k.endswith(f"gaussians_nodes.{layer}.positions"))
print(f"{layer}: {n} Gaussians mirrored")
