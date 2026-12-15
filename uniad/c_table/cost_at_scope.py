"""Summarize step timings for explicitly selected scenes and methods."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def summarize(run, config):
    scopes = {'val150': config['scene_indices'], 'recon30': config.get('recon30_scene_indices', [])}
    out = {}
    arms = config['arms']
    if not arms or len(set(arms)) != len(arms) or not scopes['val150']:
        raise ValueError('Expected unique methods and a nonempty selection')
    if not set(scopes['recon30']) <= set(scopes['val150']):
        raise ValueError('Reconstruction scenes must belong to the evaluation set')
    for scope, scenes in scopes.items():
        if not scenes:
            continue
        if len(set(scenes)) != len(scenes):
            raise ValueError('Duplicate scene')
        out[scope] = []
        for arm in arms:
            rows = []
            for scene in scenes:
                path = run/'eval'/f'scene{scene:03d}__{arm}.jsonl'
                if path.resolve().parent != (run/'eval').resolve():
                    raise ValueError('Invalid method name')
                part = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                if not part:
                    raise ValueError(f'No steps in {path.name}')
                for row in part:
                    obs = [float(row.get('t_'+k, 0)) for k in ('cond', 'pred', 'render', 'difix', 'backbone')]
                    task = float(row['t_uniad'])
                    if not all(math.isfinite(t) and t >= 0 for t in obs+[task]):
                        raise ValueError('Invalid duration')
                    rows.append(dict(layout=obs[0], prediction=obs[1]+obs[2], difix=obs[3],
                                     backbone=obs[4], obs=sum(obs), step=sum(obs)+task, uniad=task))
            medians = {k: median(row[k] for row in rows) for k in rows[0]}
            out[scope].append(dict(arm=arm, **medians, n_steps=len(rows), n_scenes=len(scenes)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--config', type=Path, help='Defaults to config.json under the run directory')
    args = parser.parse_args()
    config = json.loads((args.config or args.run_dir/'config.json').read_text(encoding='utf8'))
    tables = summarize(args.run_dir, config)
    dest = args.run_dir/'merged'
    dest.mkdir(exist_ok=True)
    protocol = 'Pooled step medians in seconds. Observation excludes JPEG and offline detection.'
    lines = [protocol]
    for name, table in tables.items():
        lines.extend(['', f'## {name}', '', '| '+' | '.join(table[0])+' |', '| --- '*len(table[0])+'|'])
        for row in table:
            lines.append('| '+' | '.join(str(v) for v in row.values())+' |')
    (dest/'cost.json').write_text(json.dumps(dict(protocol=protocol, **tables), indent=2), encoding='utf8')
    (dest/'cost.md').write_text('\n'.join(lines)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
