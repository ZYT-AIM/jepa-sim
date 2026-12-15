# Checkpoint handling

## Pretrained predictors

The separate `codex/models-v1.0.0` branch stores one Git LFS bundle (206 MB). From the main
source checkout, use Bash with Git LFS and the [CPU test environment](../docs/README_REPRODUCTION.md).
Keep the source checkout on `main`. Choose unused sibling directories for both commands.

```bash
git clone --single-branch --branch codex/models-v1.0.0 "$(git remote get-url origin)" ../jepasim-bundle
git -C ../jepasim-bundle lfs pull
export WEIGHTS="$PWD/../jepasim-weights"
python -B tools/install_models.py ../jepasim-bundle/jepasim-models-v1.0.0.zip "$WEIGHTS"
```

The installer checks the pinned ZIP digest before extraction. It verifies the [manifest](manifest.json),
loads each predictor strictly and checks CPU inference. The bundle contains UniAD rollout step 6,000,
LTF teacher-forced step 45,495 and feature normalization. Obtain the matching frozen host weights
and datasets separately. Compare their host checkpoint hashes with `teacher_sha256` in the manifest.

### Evaluate without retraining

After [UniAD setup](../uniad/README.md#data-preparation), use a fresh benchmark directory.
Keep the original host checkpoint and preprocessing. In the inference and evaluation commands
replace `$UNIAD_BENCH/train_ro/iter_6000.pt` with `$WEIGHTS/uniad.pt` and install the matching statistics.

```bash
mkdir -p "$UNIAD_BENCH/feat"
cp -n "$WEIGHTS/level_stats_1x_hf.pt" "$UNIAD_BENCH/feat/"
cmp "$WEIGHTS/level_stats_1x_hf.pt" "$UNIAD_BENCH/feat/level_stats_1x_hf.pt"
```

After [OpenScene configuration](../navsim/README.md#data-preparation), use the generated
`evaluation.json` in a fresh run. To keep its default predictor path, run the following from
the repository root, then follow the [inference](../navsim/README.md#inference) or
[evaluation](../navsim/README.md#evaluation) instructions. Keep the original LTF and FlowSim dependencies.

```bash
mkdir -p artifacts/navsim/sequence/tf
ln -s "$WEIGHTS/navsim.pt" artifacts/navsim/sequence/tf/featsim_ltf.pt
```

For full splits, keep the paper-mode checks described in both guides. Validation on synthetic
inputs does not measure planning performance.

## Training your own predictors

Train a predictor with the [UniAD](../uniad/README.md) or [NAVSIM](../navsim/README.md) procedure. Obtain host models from the providers linked in those guides. Keep downloaded and generated files outside the source distribution.

- For UniAD, compute feature statistics with the same host weights and preprocessing used for training. Evaluate with the rollout checkpoint.
- For NAVSIM, evaluate the teacher-forced checkpoint autoregressively with the final fused BEV interface.

Use only trusted models, datasets, cache files and configuration files. Some upstream integrations and legacy data readers use Python pickle. Verify checksums against a trusted source before loading files.

## Optional export validation

The validator targets packaged predictors with a matching, separately supplied manifest. It does not accept arbitrary training snapshots. Use the manifest corresponding to your export.

```bash
python tools/check_models.py --model uniad --weights-dir "$WEIGHTS" --manifest "$MANIFEST"
```

The manifest maps `models` to entries named `uniad` or `navsim`. Each entry provides `filename`, `sha256`, `state_dict_sha256`, `teacher_sha256` and `parameters`. The UniAD entry also needs a `normalization` object with its own filename and SHA-256 digest. A successful check covers integrity and selected numerical properties. It does not grant redistribution rights.

## Export a predictor for separate review

Start from trusted, locally generated paper checkpoints. Set `EXPORT` to a directory outside the source checkout. Each destination must be new. For UniAD, supply the frozen teacher used to extract the training features and the corresponding statistics.

```bash
python tools/export_public_weights.py --model uniad \
  --checkpoint "$UNIAD_BENCH/train_ro/iter_6000.pt" --teacher "$UNIAD_CKPT_HF" \
  --stats "$UNIAD_BENCH/feat/level_stats_1x_hf.pt" --out "$EXPORT/uniad"
python tools/export_public_weights.py --model navsim \
  --checkpoint artifacts/navsim/sequence/tf/featsim_ltf.pt --teacher "$LTF_CKPT" --out "$EXPORT/navsim"
for model in uniad navsim; do
  python tools/check_models.py --model "$model" --weights-dir "$EXPORT/$model" \
    --manifest "$EXPORT/$model/manifest.json"
done
```

The exporter rebuilds metadata from approved paper settings, copies the exact tensor values into independent storage and performs strict loading and a CPU forward check before writing the final directory. The manifest retains the public teacher fingerprint, tensor checksum, parameter count and exported file checksums. Training paths, optimizer state, sampler state and raw training checkpoint digests are excluded. For older snapshots without a teacher fingerprint, verify the provenance of the supplied teacher and statistics separately.

For evaluation, point the UniAD predictor argument to `uniad.pt` and place its exported statistics in the feature statistics directory of a fresh run. For NAVSIM, set `featsim_checkpoint` in the evaluation JSON to the absolute location of `navsim.pt` before planning. Never publish training snapshots or evaluation directories as part of the source ZIP.
