"""Export one trusted predictor into a new directory outside the source tree."""
import argparse
import json
from pathlib import Path
import re
import tempfile

import torch

from check_models import check_metadata, file_sha256, require, state_sha256, validate

ROOT = Path(__file__).resolve().parents[1]
GRIDS = [(116, 200), (58, 100), (29, 50), (15, 25)]
CUT = 'ltf/final_fused_bev_v1'


def pick(source, expected):
    """Rebuild metadata from a closed schema. Never serialize arbitrary fields."""
    for key, value in expected.items():
        if source[key] != value:
            raise ValueError(f'Unexpected paper setting: {key}')
    return expected


def copy_tensor(value):
    # Discard backing storage, tensor subclasses and attached Python attributes.
    require(type(value) is torch.Tensor and value.layout == torch.strided, 'Expected a dense tensor')
    return value.detach().clone(memory_format=torch.contiguous_format)


def normalization(source, widths):
    result = {}
    for key in ('mean', 'std'):
        require(len(source[key]) == len(widths), 'Wrong number of feature levels')
        result[key] = []
        for value, width in zip(source[key], widths):
            require(value.shape == (width,), 'Wrong feature width')
            result[key].append(copy_tensor(value))
    return result


def pack(name, raw, stats=None, teacher=None):
    require(name in ('uniad', 'navsim'), 'Unknown predictor')
    state = {k: copy_tensor(v) for k, v in raw['model'].items()}
    digest = state_sha256(state)
    result = dict(model=state, release=dict(format_version=1, state_dict_sha256=digest))
    if name == 'uniad':
        params = dict(level_pools=[8, 4, 2, 1], depth=8, enable_layout=True, residual=True,
                      warp_levels=(0, 1), flow_px=32.)
        args = dict(rollout='sliding', ctx=4, F=8, T=12, F_schedule='0:2,1000:4,2000:8',
                    map_layout=True, sweeps=True, lr=.0001, warmup=300, wd=.04, ckpt='hf',
                    pools=[8, 4, 2, 1], depth=8, no_layout=False, residual=True, warp_levels=[0, 1])
        require(not raw['args'].get('assoc_layout') and not raw['model_kwargs'].get('assoc_layout'),
                'Unexpected associated layout')
        pick(raw, dict(step=6000))
        require(set(raw['model_kwargs']) <= set(params) | {'assoc_layout', 'use_activation_checkpointing'},
                'Unrecognized model options')
        pick(stats, dict(ckpt='hf', scale=1.0))
        require([tuple(g) for g in stats['level_grids']] == GRIDS, 'Wrong normalization grids')
        norm = dict(**normalization(stats, [256]*4), ckpt='hf', scale=1., level_grids=GRIDS)
        if 'normalization' in raw:
            for key in ('mean', 'std'):
                require(all(torch.equal(a, b) for a, b in zip(norm[key], raw['normalization'][key])),
                        'Normalization differs from embedded tensors')
        expected = raw.get('teacher_sha256') or raw.get('signature', {}).get('host')
        require(teacher and (not expected or teacher == expected), 'Provide the matching frozen teacher')
        result.update(model_kwargs=pick(raw['model_kwargs'], params), args=pick(raw['args'], args),
                      step=6000, teacher_sha256=teacher, normalization=norm)
    else:
        from sys import path
        path.insert(0, str(ROOT/'navsim/core'))
        from bev_features import predictor_kwargs
        params = predictor_kwargs()
        require(set(raw['predictor_kwargs']) == set(params), 'Unrecognized predictor options')
        config = dict(world_size=8, batch_size=1, gradient_accumulation_steps=1, tf_lr=.0003, warp_levels=[])
        result.update(pick(raw, dict(feature_cut=CUT, stage='tf', step=45495, history_frames=4,
                                     step_seconds=.5, prediction_mode='sliding_ar')))
        expected = raw['ltf_sha256']
        require(not teacher or teacher == expected, 'Frozen LTF differs')
        teacher = expected
        result.update(predictor_kwargs=pick(raw['predictor_kwargs'], params),
                      config=pick(raw['config'], config), ltf_sha256=teacher,
                      **normalization(raw, [512]))
    require(re.fullmatch('[0-9a-f]{64}', teacher), 'Invalid teacher digest')
    check_metadata(result)
    return result, dict(teacher_sha256=teacher, state_dict_sha256=digest)


def export(name, checkpoint, output, stats=None, teacher=None):
    output = output.resolve()
    require(not output.is_relative_to(ROOT) and not output.exists(), 'Choose a new external output directory')
    raw = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if name == 'uniad':
        require(stats is not None and teacher is not None, 'UniAD requires --stats and --teacher')
        expected = raw.get('signature', {}).get('normalization')
        require(not expected or file_sha256(stats) == expected, 'Statistics file mismatch')
    data = torch.load(stats, map_location='cpu', weights_only=True) if stats else None
    result, entry = pack(name, raw, data, file_sha256(teacher) if teacher else None)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/'export'
        stage.mkdir()

        def save(filename, obj):
            torch.save(obj, stage/filename)
            return dict(filename=filename, sha256=file_sha256(stage/filename))

        entry.update(save(name+'.pt', result))
        if name == 'uniad':
            entry['normalization'] = save('level_stats_1x_hf.pt', result['normalization'])
        manifest = dict(models={name: entry})
        report = validate(name, stage, manifest, discover_parameters=True)
        entry['parameters'] = report['parameters']
        (stage/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf8')
        stage.rename(output)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['uniad', 'navsim'], required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stats', type=Path)
    parser.add_argument('--teacher', type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.model, args.checkpoint, args.out, args.stats, args.teacher), indent=2))
