# Reproduction guide

## CPU smoke tests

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

## Training and evaluation

Use the separate Linux environments described in the [UniAD guide](../uniad/README.md) and [NAVSIM guide](../navsim/README.md). Acquire dataset access and frozen host weights from their providers. Keep the source distribution separate from runtime outputs.

## Source audit

Use a clean, single-branch clone of `main` for the source audit. The audit scans every local ref, including remote-tracking branches. The separate `gh-pages` branch contains the project site's videos and replay data.

```bash
git clone --single-branch --branch main https://github.com/ZYT-AIM/jepa-sim.git
cd jepa-sim
```

Run `python -B tools/check_release.py` in a clean checkout. Use `--root` for an exported directory, `--report` for a JSON inventory outside that directory and repeated `--release-title` options for proposed titles. The audit checks paths, source text, Python syntax and, when available, local Git history. It rejects unlisted files, archives, model weights, symbolic links and unreviewed media. Each approved README image must match both its path and SHA-256 digest in `REVIEWED_IMAGES`. Review the visible content and metadata before changing any digest. Review dependencies, data rights and licensing separately.

## Full benchmark checks

For the full UniAD evaluation, use `--paper-mode` when merging all shards. For NAVSIM, pass `--paper-mode` to the initial configuration command. Keep it off for mini splits. See the two integration guides for the exact populations and training settings. The checks verify the configured protocol and observed coverage. They do not assert that a newly trained model reaches a particular score.

## Packaging a reviewed revision

Keep all audit inputs, reports, checkpoints and generated data outside the source directory. In a clean checkout, set `REVIEW` to a separate, existing private directory. Put any organization-specific restricted terms in `terms.txt` there, one literal per line.

```bash
python -B tools/check_release.py --terms "$REVIEW/terms.txt" --report "$REVIEW/checkout.json"
git archive --format=zip -o "$REVIEW/source.zip" HEAD
python -B tools/check_release.py --archive "$REVIEW/source.zip" --terms "$REVIEW/terms.txt" \
  --baseline "$REVIEW/checkout.json" --report "$REVIEW/archive.json"
```

Inspect the checkout report before accepting it as the baseline. A baseline comparison verifies file identity. A ZIP does not contain commit history, so keep the checkout check as a separate step. Review any proposed release title with `--release-title`. Generated logs and per-scene records are local experiment artifacts and may contain file paths or dataset identifiers.
