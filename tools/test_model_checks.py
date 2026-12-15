"""Integrity failures must be caught before loading released model weights."""

import pytest
import torch

from check_models import check_metadata, normalization_check, state_sha256


def test_state_hash_detects_tensor_changes_but_not_dictionary_order():
    first = {'a': torch.tensor([1., 2.]), 'b': torch.tensor([3.])}
    assert state_sha256(first) == state_sha256(dict(reversed(list(first.items()))))
    second = {key: value.clone() for key, value in first.items()}
    second['a'][0] += 1
    assert state_sha256(first) != state_sha256(second)


def test_nonpositive_or_nonfinite_normalization_is_rejected():
    normalization_check([torch.zeros(2)], [torch.ones(2)], [2])
    for bad in (torch.zeros(2), torch.tensor([1., float('nan')])):
        with pytest.raises(ValueError, match='positive standard deviation'):
            normalization_check([torch.zeros(2)], [bad], [2])
    with pytest.raises(ValueError, match='Unsupported'):
        check_metadata(object())


def test_nested_paths_in_checkpoint_metadata():
    host = '.'.join(map(str, [10, 5, 2, 3]))
    with pytest.raises(ValueError, match='Private location'):
        check_metadata({'config': [{'location': host}]})


def test_export_strips_training_state_and_storage(tmp_path, monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'navsim/core'))
    from export_public_weights import pack, export
    from bev_features import predictor_kwargs
    base = torch.arange(4096, dtype=torch.float32)
    data = dict(model={'tiny': base[:2]}, ltf_sha256='a'*64, predictor_kwargs=predictor_kwargs(),
                config=dict(world_size=8, batch_size=1, gradient_accumulation_steps=1,
                            tf_lr=.0003, warp_levels=[], source_config='local'),
                feature_cut='ltf/final_fused_bev_v1', stage='tf', step=45495,
                history_frames=4, step_seconds=.5, prediction_mode='sliding_ar',
                mean=[torch.zeros(512)], std=[torch.ones(512)], optimizer={}, rank_rng=[])
    result, entry = pack('navsim', data)
    assert 'rank_rng' not in result and 'optimizer' not in result
    assert 'source_config' not in result['config']
    assert result['model']['tiny'].untyped_storage().nbytes() == 8
    assert entry['state_dict_sha256'] == state_sha256(data['model'])
    # The state is deliberately incomplete. Native strict loading must prevent publication.
    torch.save(data, tmp_path/'bad.pt')
    with pytest.raises(RuntimeError, match='state_dict'):
        export('navsim', tmp_path/'bad.pt', tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_reject_local_paths():
    check_metadata({'normalization': 'embedded mean/std'})
    with pytest.raises(ValueError):
        check_metadata({'output': '/scratch/example/run'})
