"""Merge on-log evaluation shards; report only locally evaluated arms.

Historical BEV-warp result archives are not required or mixed into this summary.
"""
import argparse
import glob
import json
import os
import pickle
import re
from pathlib import Path
import numpy as np
from aggregation import cluster_boot

KS = (1, 3, 5, 8)
DT = {k: k*.5 for k in KS}

def load_eval(d):
    shards = sorted(glob.glob(os.path.join(d, 'shard*of*.pkl')))
    if not shards:
        raise ValueError('No evaluation shards')
    parts = []
    for path in shards:
        with open(path, 'rb') as stream:
            parts.append(pickle.load(stream))
    ns = {int(os.path.basename(p).split('of')[1].split('.')[0]) for p in shards}
    if ns != {len(shards)}:
        raise ValueError('Incomplete shards')
    indices = [int(re.fullmatch(r'shard(\d+)of\d+\.pkl', Path(p).name).group(1)) for p in shards]
    if sorted(indices) != list(range(len(shards))):
        raise ValueError('Missing or repeated shard index')
    arms = parts[0]['arms']
    keys = ('arms', 'ks', 'ckpt', 'ctx', 'convention', 'cfg', 'preds', 'inputs', 'render_roots')
    for key in keys:
        if any(p.get(key) != parts[0].get(key) for p in parts):
            raise ValueError(f'Shard mismatch: {key}')
    if not arms or len(set(arms)) != len(arms) or tuple(parts[0]['ks']) != KS:
        raise ValueError('Invalid arm or horizon protocol')
    inputs = parts[0].get('inputs')
    if len(parts) > 1 or inputs is not None:
        def valid(x):
            return isinstance(x, str) and re.fullmatch('[0-9a-f]{64}', x)
        if not inputs or not all(valid(inputs.get(k)) for k in ('host', 'normalization')):
            raise ValueError('Missing input fingerprints. Regenerate all shards.')
        preds = parts[0]['preds']
        if set(preds) != {a for a in arms if a.startswith('pred:')} or any(
                not valid(v.get('sha256')) for v in preds.values()):
            raise ValueError('Missing predictor fingerprints')
    for part in parts:
        for k in KS:
            count = len(part['meta'][k]['target_token'])
            if any(len(v) != count for v in part['meta'][k].values()):
                raise ValueError('Metadata rows do not match targets')
            for arm in arms:
                row = part['rec'][arm][k]
                if set(row) != set(parts[0]['rec'][arm][k]) or any(len(v) != count for v in row.values()):
                    raise ValueError('Shard metrics or sample counts differ')
    scenes = [scene for part in parts for scene in part['scenes']]
    if len(scenes) != len(set(scenes)):
        raise ValueError('Scene ownership overlaps across shards')
    rec = {n: {k: {m: np.concatenate([p['rec'][n][k][m] for p in parts]) for m in parts[0]['rec'][n][k]} for k in KS} for n in arms}
    meta = {k: {f: np.concatenate([p['meta'][k][f] for p in parts]) for f in parts[0]['meta'][k]} for k in KS}
    ref = {f: np.concatenate([p['ref'][f] for p in parts]) for f in parts[0]['ref']}
    info = dict(inputs=inputs, ckpt=parts[0]['ckpt'], ctx=parts[0]['ctx'], n_shards=len(parts), preds=parts[0]['preds'],
                scenes=sum((p['scenes'] for p in parts), []),
                sec_rollout={k: float(np.mean([p['sec_rollout'][k] for p in parts if k in p['sec_rollout']])) for k in parts[0]['sec_rollout']},
                sec_uniad=float(np.mean([p['sec_per_uniad_step'] for p in parts])),
                wall_s_max=float(max(p['wall_s'] for p in parts)), wall_s_sum=float(sum(p['wall_s'] for p in parts)))
    for k in KS:  # 各臂行顺序必须与 meta 一致
        if len(meta[k]['target_token']) != len(set(meta[k]['target_token'])):
            raise ValueError('Duplicate target token at the same horizon')
        for n in arms:
            if not all(len(value) == len(meta[k]['target_token']) for value in rec[n][k].values()):
                raise ValueError(f'Misaligned records for {n}, horizon {k}')
    return arms, rec, meta, ref, info


def summarize(arms, records, meta, boot=1000):
    result = {subset: {} for subset in ('geom', 'refdet')}
    result['paired_differences'] = {subset: {} for subset in ('geom', 'refdet')}
    for subset in ('geom', 'refdet'):
        for arm in arms:
            result[subset][arm] = {}
            for k in KS:
                groups = np.asarray(meta[k]['scene'])
                mask = np.ones(len(groups), dtype=bool) if subset == 'geom' else np.asarray(records[arms[0]][k]['det_n_ref']) > 0
                result[subset][arm][str(k)] = {}
                for name, values in records[arm][k].items():
                    values = np.where(mask, np.asarray(values, dtype=float), np.nan)
                    mean, lower, upper = cluster_boot(values, groups, boot, np.random.default_rng(0))
                    result[subset][arm][str(k)][name] = dict(mean=mean, lower95=lower, upper95=upper,
                                                         finite_samples=int(np.isfinite(values).sum()))
                    if arm.startswith('pred:') and 'copy_last' in records and name in records['copy_last'][k]:
                        differences = values-np.asarray(records['copy_last'][k][name], dtype=float)
                        delta, lo, hi = cluster_boot(differences, groups, boot, np.random.default_rng(0))
                        result['paired_differences'][subset].setdefault(arm, {}).setdefault(str(k), {})[name] = dict(
                            diff=delta, lower95=lo, upper95=hi, finite_samples=int(np.isfinite(differences).sum()))
    return result


def check_paper(arms, records, meta, info):
    """Verify the full on-log comparison, independently of custom smoke runs."""
    if (len(info['scenes']) != 150 or set(map(int, info['scenes'])) != set(range(150)) or info['ctx'] != 4
            or info['ckpt'] != 'hf' or not info['inputs'] or info['inputs']['max_anchors']):
        raise ValueError('Expected all 150 validation scenes, context four and no anchor cap')
    if not {'identity', 'copy_last'} <= set(arms) or not any(
            p['stage'] == 'sliding' and p['step'] == 6000 and p['map_layout']
            and p['ctx'] == 4 and not (p['assoc'] or p['det'] or p['kv'])
            and p['dtype'] == 'bf16' for p in info['preds'].values()):
        raise ValueError('Expected the rollout predictor and reference arms')
    common = None
    for k in KS:
        mask = records['identity'][k]['det_n_ref'] > 0
        targets = set(meta[k]['target_token'][mask])
        if len(targets) != 3878 or (common is not None and targets != common):
            raise ValueError('Expected 3878 identical refdet targets at each offset')
        common = targets
        for arm in arms:
            row = records[arm][k]
            if not np.array_equal(row['det_n_ref'] > 0, mask):
                raise ValueError('Inconsistent reference masks')
            for field in ('plan_ade', 'plan_fde'):
                values = row[field][mask]
                if not np.isfinite(values).all() or (arm == 'identity' and np.abs(values).max() > 1e-6):
                    raise ValueError(f'Invalid planning result: {arm}, {field}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('eval_dir', type=Path)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--paper-mode', action='store_true')
    args = ap.parse_args()
    arms, records, meta, reference, info = load_eval(args.eval_dir)
    if args.paper_mode:
        check_paper(arms, records, meta, info)
    info['paper_mode'] = args.paper_mode
    summary = summarize(arms, records, meta, args.boot)
    def finite_json(value):
        if isinstance(value, dict):
            return {str(k): finite_json(v) for k, v in value.items()}
        if isinstance(value, list):
            return [finite_json(v) for v in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    payload = finite_json(dict(info=info, aggregation='sample mean; scene-cluster bootstrap', summary=summary))
    (args.eval_dir/'summary.json').write_text(json.dumps(payload, indent=2, default=str, allow_nan=False)+'\n')
    lines = ['# On-log agreement', '', '| Subset | Arm | Horizon (s) | Metric | Mean | 95% CI |',
             '|---|---|---:|---|---:|---|']
    for subset in ('geom', 'refdet'):
        for arm, horizons in summary[subset].items():
            for k, metrics in horizons.items():
                for metric, row in metrics.items():
                    lines.append(f"| {subset} | {arm} | {DT[int(k)]} | {metric} | {row['mean']:.6g} | [{row['lower95']:.6g}, {row['upper95']:.6g}] |")
    (args.eval_dir/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
