# JEPA-SIM

<a href="#abstract" title="Paper abstract"><img src="docs/assets/badges/paper.png" alt="Paper (PDF)" width="105" height="24"></a>
<a href="website/index.html" title="Project page (open locally)"><img src="docs/assets/badges/project-page.png" alt="Project Page (Web)" width="148" height="24"></a>
<a href="docs/README_REPRODUCTION.md" title="Supplementary reproduction guide"><img src="docs/assets/badges/supplement.png" alt="Supplement (PDF)" width="141" height="24"></a>
<a href="website/index.html#demo" title="Interactive synthetic scenes"><img src="docs/assets/badges/demo.png" alt="Synthetic demo" width="165" height="24"></a>
<a href="#pretrained-models" title="Model instructions"><img src="docs/assets/badges/models.png" alt="Models v1.0.0" width="123" height="24"></a>
<a href="#citation" title="BibTeX citation"><img src="docs/assets/badges/cite.png" alt="Cite (BibTeX)" width="112" height="24"></a>

*The badges link to local documentation and examples. The [model bundle](models/README.md#pretrained-predictors) is distributed separately. Paper PDFs and recordings are excluded.*

> **[JEPA-SIM: Render-Free Closed-Loop Driving Simulation](#abstract)**<br>
> Linqi Yang · Shengyi Chen · Mantang Guo · Xiaozhi Chen

**Can a driving simulator skip rendering camera images?** JEPA-SIM predicts the visual features
a frozen driving model needs to plan its next move.

[Project page](website/index.html) · [Reproduction guide](docs/README_REPRODUCTION.md) · [UniAD](uniad/README.md) · [NAVSIM](navsim/README.md)

[Method](#method) · [Results](#results) · [Getting started](#getting-started) · [Models](#pretrained-models) · [Inference](#inference) · [Training](#training) · [Evaluation](#evaluation) · [Citation](#citation)

## Abstract

**TL;DR** — Predicting observations directly in feature space brings the simulated plans closer to
the same model’s real-image plans. Observation generation is **10× faster** than SplatAD on nuScenes
and **≈18× faster** than OmniRe on OpenScene.

<details>
<summary>Read the abstract</summary>

Closed-loop driving simulation requires observations that respond to a driving policy’s executed
actions. Rendering camera images and re-encoding them incurs repeated computation and can introduce
reconstruction artifacts into the policy’s inputs. We present JEPA-SIM, a render-free simulator that
predicts multi-camera features directly while keeping the downstream driving model frozen. Following
the principle of joint-embedding predictive architectures (JEPA), the predictor learns from real-image
features produced by the same frozen encoder, conditioned on feature history, executed ego motion,
and camera-space agent and map layouts. We train the predictor on its own predicted histories to
expose it to accumulated errors during closed-loop rollout.

On nuScenes and OpenScene, JEPA-SIM improves open-loop planning consistency over rendering-based
simulators, with 10–18× faster observation generation.

The two integrations use different training schedules. UniAD learns from predicted histories
during rollout fine-tuning. Latent TransFuser uses teacher forcing during training and feeds
predictions back into the history during evaluation.

</details>

## News

- The source release includes training and evaluation code for UniAD and camera-only Latent TransFuser.
- Both integrations support [full benchmark checks](docs/README_REPRODUCTION.md#full-benchmark-checks).
  For a quick test without datasets or checkpoints, see [Development](#development).

## Method

![JEPA-SIM observation and action loop, projected layouts and predictor training](docs/assets/method-figure2.png)

*Figure 2.* A turn changes the ego pose, which changes where lanes and other vehicles appear in
each camera. JEPA-SIM uses those projections to predict what the driving model will see next.

1. **Initialize.** Encode four real frames with the frozen image encoder to build the feature history.
2. **Predict.** Combine that history with the executed motion and projected map and agent layouts to predict the next features.
3. **Close the loop.** Feed the prediction to the frozen driving model, execute its action and append the predicted features to the history.

<details>
<summary><strong>Where do the predicted features enter UniAD and Latent TransFuser?</strong></summary>

![Feature injection points for UniAD and Latent TransFuser](docs/assets/interfaces-figure-s2.png)

*Figure S2 (b–c).* Each driving model has its own predictor. The choice of interface determines which
parts of the frozen model run at every step.

| Driving model | Predicted observation | What runs downstream |
|---|---|---|
| [UniAD](uniad/README.md#predictor-interface) | Six cameras, four feature pyramid levels (P3–P6) | BEVFormer, temporal memory, perception and planning |
| [Latent TransFuser](navsim/README.md#predictor-interface) | Fused bird’s-eye view (BEV) tensor `[B, 512, 8, 8]` | Frozen task heads |

UniAD processes projected layouts with pixel unshuffle and convolutions. The OpenScene predictor
pools layout features onto the BEV grid. Both predictors keep their histories standardized and
undo channel normalization before passing a prediction to the driving model.

</details>

## Results

### Planning consistency on public datasets

**How closely does the model reproduce its own plans?** We compare plans from simulated observations
with plans from real images using the same frozen model. Both runs follow logged ego motion and
scene layouts. We compare JEPA-SIM with two rendering baselines at a **0.5 s observation offset**
(Tables 1–2 of the manuscript).

| Dataset / driving model | Simulator | Plan ADE ↓ | Plan FDE ↓ | Observation time ↓ |
|---|---|---:|---:|---:|
| nuScenes / UniAD | SplatAD | 0.310 m | 0.640 m | 280 ms |
| | OmniRe | 0.274 m | 0.575 m | 379 ms |
| | **JEPA-SIM** | **0.165 m** | **0.340 m** | **28 ms** |
| OpenScene / Latent TransFuser | SplatAD | 0.807 m | 1.938 m | 112 ms |
| | OmniRe | 0.614 m | 1.606 m | 248 ms |
| | **JEPA-SIM** | **0.293 m** | **0.743 m** | **14 ms** |

ADE averages displacement error across waypoints. FDE measures it at the last waypoint.
Observation time covers rendering and image encoding or direct feature prediction per step.
It excludes planning and control.

These are manuscript results. The CPU tests below check the implementation on synthetic inputs.

<details>
<summary><strong>What happens when a passing car disappears in the rendered view?</strong></summary>

![A passing car at night in the real and rendered views, with P4 feature errors and UniAD detections](website/assets/feature-evidence.png)

*Figure 6.* At a 1.5 s offset, the SplatAD rendering loses a passing vehicle. The same frozen
UniAD detects it from JEPA-SIM features. Lighter regions on the shared scale indicate smaller
P4 feature errors relative to the real-image features.

</details>

<details>
<summary><strong>Longer rollouts, training ablation and evaluation protocols</strong></summary>

The observation offset measures how long the simulator has generated features. The planner’s
waypoint horizon stays fixed. At the longest reported offsets, JEPA-SIM reaches **0.454 / 0.977 m**
Plan ADE/FDE at 4.0 s on nuScenes and **0.421 / 1.073 m** at 1.5 s on OpenScene.

| UniAD training | 0.5 s | 1.5 s | 2.5 s | 4.0 s |
|---|---:|---:|---:|---:|
| Teacher forcing only | **0.164 m** | 0.287 m | 0.397 m | 0.530 m |
| Rollout fine-tuning | 0.165 m | **0.279 m** | **0.362 m** | **0.454 m** |

*Table 5, Plan ADE.* Both predictors make similar first-step predictions. Training on generated
histories reduces ADE by **14.3%** at 4.0 s.

- **nuScenes** · 150 validation scenes and 3,878 common `refdet` targets per offset, averaged over target frames.
- **OpenScene** · 11,774 targets in 131 camera-complete navtest logs, using `per_token_mean`.

</details>

## Getting started

Choose the driving model you want to evaluate. Both integrations support single-GPU inference.
The paper’s training recipes use eight GPUs with one clip per GPU.

| Integration | Install | Prepare data and frozen weights | Run after training |
|---|---|---|---|
| **UniAD** | [MMDetection3D](uniad/README.md#installation) | [nuScenes + UniAD 2.0](uniad/README.md#data-preparation) | [One scene](#inference) |
| **NAVSIM** | [FlowSim + NAVSIM](navsim/README.md#installation) | [OpenScene + Latent TransFuser](navsim/README.md#data-preparation) | [One target](navsim/README.md#inference) |

### Installation

Clone the repository and run the examples from its root in Bash. Open `website/index.html` locally in a browser with the repository folders intact. The six interactive scenes are synthetic illustrations. The benchmark charts report manuscript values. Use separate Linux environments for the two integrations.
Follow the installation and data preparation links above before running any GPU commands.
Keep the environment variables from the corresponding guide set in your shell.

### Pretrained models

[Install the two pretrained predictors](models/README.md#pretrained-predictors) from the separate
`codex/models-v1.0.0` branch or [train a predictor](#training). The paths below are training outputs.
For pretrained inference, follow the [evaluation setup](models/README.md#evaluate-without-retraining).
Obtain datasets and frozen host weights from the providers in the integration guides.
See [checkpoint handling](models/README.md) for normalization and validation requirements.

| Integration | Predictor used for inference |
|---|---|
| UniAD | `$UNIAD_BENCH/train_ro/iter_6000.pt` |
| Latent TransFuser | `artifacts/navsim/sequence/tf/featsim_ltf.pt` |

### Inference

Start with one GPU and a fresh output directory. These checks exercise the trained predictor
before you launch the full evaluation.

<details>
<summary><strong>UniAD · Run one complete nuScenes scene</strong></summary>

After training, evaluate all legal anchors in one logged scene on a single GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python uniad/a_table/a_eval.py \
  --ckpt hf --scenes 0 --ctx 4 \
  --pred "featsim=$UNIAD_BENCH/train_ro/iter_6000.pt" \
  --out "$UNIAD_BENCH/inference_smoke"
python uniad/a_table/a_merge.py "$UNIAD_BENCH/inference_smoke"
```

The script initializes real feature history and UniAD memory at each anchor, generates the following observations,
and feeds them through the frozen planner. It writes `shard0of1.pkl` with metric records and run metadata;
the merger writes `summary.json` and `summary.md`. Add `--max-anchors 1` for a faster startup check.
The complete-scene run supplies common-target summaries at every offset.
Use a new output directory for each run.

</details>

<details>
<summary><strong>NAVSIM · Run one OpenScene target</strong></summary>

After training, resolve the generated evaluation config for a one-target inference run on one GPU:

```bash
python - <<'PY'
import json
from pathlib import Path
from eval_sequence import evaluation_config

root = Path('artifacts/navsim')
config = evaluation_config(json.loads((root/'evaluation.json').read_text()), root/'sequence')
config['limit_tokens'] = 1
(root/'inference_smoke.json').write_text(json.dumps(config, indent=2)+'\n')
PY
CUDA_VISIBLE_DEVICES=0 python navsim/core/eval_open_loop.py \
  --config artifacts/navsim/inference_smoke.json --out artifacts/navsim/inference_smoke --preflight
CUDA_VISIBLE_DEVICES=0 python navsim/core/eval_open_loop.py \
  --config artifacts/navsim/inference_smoke.json --out artifacts/navsim/inference_smoke
```

The preflight checks external modules, inputs and the locked upstream revision. The actual run also verifies
the real-image/frozen-interface identity and predictor checkpoint metadata before writing metrics.
The smoke config evaluates the same configured arms, including FlowSim VH, on one target.
It writes `tokens.json`, `records.json`, `identity_checks.json`, `stats.json` and `results.md` below the smoke directory.
Use a new directory for another inference attempt.

</details>

## Training

Both recipes start with four real observations and keep the driving model frozen.
The predictors differ in how they learn to handle longer rollouts.

| Predictor | Training procedure | Instructions |
|---|---|---|
| UniAD | Train with teacher forcing, then fine-tune on predicted histories. Train the teacher-forcing control separately from the same initialization for Table 5. | [All three stages](uniad/README.md#training) |
| Latent TransFuser | Cache fused BEV features, compute normalization statistics and train on five-frame windows with teacher forcing. | [Cache and train](navsim/README.md#training) |

For a full OpenScene run, add `--paper-mode` when you first run `navsim/configure.py`
during [data preparation](navsim/README.md#data-preparation). Use the generated configurations
throughout training and evaluation. Leave this flag off for small splits.

## Evaluation

Use the same frozen weights for the real-image reference and the simulated observations.
The tables above measure agreement with the model’s own plans. Error against a human
driver’s trajectory answers a different question.

<details>
<summary><strong>Table 1 · UniAD on the nuScenes validation split</strong></summary>

```bash
CUDA_VISIBLE_DEVICES=0 python uniad/a_table/a_eval.py --ckpt hf --scene-set all \
  --pred "featsim=$UNIAD_BENCH/train_ro/iter_6000.pt" \
  --out "$UNIAD_BENCH/onlog"
python uniad/a_table/a_merge.py "$UNIAD_BENCH/onlog" --paper-mode
```

Read the common `refdet` results in `summary.md`. The [full merge](uniad/README.md#evaluation)
checks 150 scenes and 3,878 common targets at each offset. For a subset, omit `--paper-mode`.

</details>

<details>
<summary><strong>Table 2 · Latent TransFuser on OpenScene navtest</strong></summary>

```bash
python navsim/core/eval_sequence.py plan --config artifacts/navsim/evaluation.json \
  --out artifacts/navsim/sequence
torchrun --standalone --nproc_per_node=8 navsim/core/eval_sequence.py worker \
  --config artifacts/navsim/evaluation.json --out artifacts/navsim/sequence
python navsim/core/eval_sequence.py merge --config artifacts/navsim/evaluation.json \
  --out artifacts/navsim/sequence
```

Use `per_token_mean` in `artifacts/navsim/sequence/open_loop/stats.json`. The full benchmark
covers 11,774 targets across 131 logs. See the [evaluation guide](navsim/README.md#evaluation)
for timing and separate reconstruction baselines.

</details>

## Development

<details>
<summary><strong>Dataset-free CPU tests</strong></summary>

Use a fresh Python 3.12 environment. From the repository root, install a compatible CPU build of PyTorch and torchvision, then run these commands in Bash.

```bash
python -m pip install -r requirements-core.txt
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/uniad:$PWD/uniad/feat:$PWD/uniad/a_table:$PWD/uniad/agreement:$PWD/navsim:$PWD/navsim/core:$PWD/tools"
python -B -m pytest -q -p no:cacheprovider tools/test_model_checks.py tools/test_release.py \
  navsim/test_cache_resume.py navsim/test_paper_recipes.py navsim/test_parallel_helpers.py \
  navsim/test_sequence.py navsim/core/test_protocol.py uniad/feat/test_predictor_cpu.py \
  uniad/a_table/test_aggregation.py uniad/a_table/test_merge.py uniad/agreement/test_agreement.py \
  uniad/feat/test_training_state.py uniad/c_table/test_cost.py
python -B uniad/jepa_deps/jepa_layout_renderer.py
python -B uniad/jepa_deps/layout_adapter.py
```

These checks exercise small synthetic inputs, cache handling, configuration and metric aggregation. They do not reproduce trained-model scores.

</details>

<details>
<summary><strong>Repository structure</strong></summary>

```text
uniad/       UniAD feature prediction and nuScenes evaluation
navsim/      OpenScene cache preparation, LTF training and evaluation
models/      Checkpoint handling and export instructions
docs/        Reproduction and source audit guide
tools/       Release checks and model validation
website/     Interactive project page and synthetic driving examples
```

</details>

## Citation

If JEPA-SIM helps your research, please cite the manuscript.

```bibtex
@unpublished{yang2026jepasim,
  title  = {{JEPA-SIM}: Render-Free Closed-Loop Driving Simulation},
  author = {Yang, Linqi and Chen, Shengyi and Guo, Mantang and Chen, Xiaozhi},
  year   = {2026},
  note   = {Author manuscript}
}
```

## Acknowledgements

We thank the teams behind **UniAD**, **V-JEPA 2**, **NAVSIM** and **FlowSim** for making their
work available. See the [third-party notices](THIRD_PARTY_NOTICES.md) for source and licensing details.

No license for the original project code has been selected. Third-party components retain their own terms.
