import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cost_at_scope import summarize


def test_paired_medians(tmp_path):
    root = tmp_path/'eval'
    root.mkdir()
    cfg = dict(scene_indices=[1], recon30_scene_indices=[1], arms=['render'])
    rows = [dict(t_render=1., t_uniad=3.), dict(t_render=3., t_uniad=1.),
            dict(t_render=1., t_uniad=1.)]
    (root/'scene001__render.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    config = tmp_path/'input.json'
    config.write_text(json.dumps(cfg))
    subprocess.run([sys.executable, str(Path(__file__).with_name('cost_at_scope.py')),
                    '--run-dir', str(tmp_path), '--config', str(config)], check=True)
    table = json.loads((tmp_path/'merged/cost.json').read_text())
    assert table['val150'][0]['prediction'] == 1.
    assert table['recon30'][0]['step'] == 4.
    assert len((tmp_path/'merged/cost.md').read_text().splitlines()) > 5
    with pytest.raises(ValueError):
        summarize(tmp_path, dict(cfg, scene_indices=[1, 1]))


def test_ablation_pairs_and_elapsed_times(tmp_path):
    import c_merge
    assert len(c_merge.DEFAULT_PAIRS.split(',')) == 9
    for arm in ('tf', 'rollout', 'copy'):
        base = tmp_path/f'scene000__{arm}'
        summary = dict(warm_digest='same', at_fault=0, at_fault_agent=0, any_coll=0, dac=1,
                       dac_frac=1., progress=1., max_abs_lat=0.)
        done = dict(summary=summary, arm=arm, si=0, rows=3)
        base.with_suffix('.done.json').write_text(json.dumps(done))
        row = dict(tau=.5, lane_i=1, lane_u=1, drv_i=1, drv_u=1, n_gt=1, n_tp=1,
                   lag_n_gt=1, lag_n_match=1, lag_s=[0.])
        base.with_suffix('.jsonl').write_text(''.join(
            json.dumps(dict(row, t_pred=x, t_uniad=y))+'\n' for x, y in ((1, 3), (3, 1), (1, 1))))
    subprocess.run([sys.executable, '-X', 'utf8', c_merge.__file__, str(tmp_path), '--boot', '10'], check=True)
    data = json.loads((tmp_path/'summary.json').read_text(encoding='utf8'))
    assert any('tf:rollout' in section for section in data['paired_differences'].values())
    assert data['efficiency']['rollout']['step'] == 4.
