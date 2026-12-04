# Pretrained Checkpoint

The corresponding self-trained G1 depth-parkour checkpoint is stored in the
`InstinctMJ` repository:

```text
checkpoints/g1_parkour_no_shoe_edge_curriculum_model_52000.pt
```

Source run:

```text
InstinctMJ/logs/instinct_rl/g1_parkour_no_shoe_edge_curriculum/2026-11-30_21-41-31_noshoe-foot-volume-expanded/model_52000.pt
```

SHA-256:

```text
72ceef77c6a07a011623f2d9436ace21910586eb2bb05bddd3e5589885b50722
```

`instinct_onboard` does not load `.pt` files directly. Export the checkpoint
with the matching `InstinctMJ` task first, then place the generated
`actor.onnx`, `0-depth_encoder.onnx`, and `policy_normalizer.npz` in the
onboard model directory described in `README_zh.md`.
