"""Render six camera views for requested ego poses."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_eval import to_uint8, save_full  # noqa: E402  (模块级只有函数定义)
from nerfstudio.utils.eval_utils import eval_setup  # noqa: E402

CAMS = ('CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')   # UniAD 的相机顺序


def to4(m):
    out = torch.eye(4, dtype=torch.float64)
    out[:3, :4] = torch.as_tensor(m, dtype=torch.float64)[:3, :4]
    return out


def moved_c2w(c2w34, D_global, W34):
    """渲染世界系里的相机位姿 c2w34 [3,4] → 自车做了 global 系刚体变换 D 之后的位姿 [3,4]（float64 计算，float32 输出）。"""
    W = to4(W34)
    c = to4(c2w34)
    return (W @ D_global @ torch.linalg.inv(W) @ c)[:3, :4].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--requests', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    req = json.load(open(args.requests))
    out = Path(args.out)
    items = [it for it in req['items'] if not all((out / it['out'] / f'{c}.jpg').exists() for c in CAMS)]
    print(f'[render] {req["scene"]}: {len(req["items"])} 个请求，待渲染 {len(items)}', flush=True)
    if not items:
        return

    t0 = time.time()
    config, pipeline, ckpt_path, step = eval_setup(Path(args.config), test_mode='test')
    model = pipeline.model
    model.eval()
    ds = pipeline.datamanager.eval_dataset
    cams = ds.cameras
    fnames = [Path(p) for p in ds._dataparser_outputs.image_filenames]
    W = ds._dataparser_outputs.dataparser_transform
    assert float(ds._dataparser_outputs.dataparser_scale) == 1.0
    is_kf = cams.metadata['is_key_frame'].squeeze(-1).bool()
    by_name = {}
    for i in torch.nonzero(is_kf).squeeze(-1).tolist():
        assert fnames[i].name not in by_name, f'重名图像 {fnames[i].name}'
        by_name[fnames[i].name] = i
    print(f'[render] 加载 {time.time() - t0:.0f}s step={step} 关键帧图像 {len(by_name)} 张', flush=True)

    n = 0
    t1 = time.time()
    with torch.no_grad():
        for it in items:
            D = None if it['D'] is None else torch.as_tensor(it['D'], dtype=torch.float64)
            if D is not None and torch.allclose(D, torch.eye(4, dtype=torch.float64), atol=0, rtol=0):
                D = None
            for c in CAMS:
                i = by_name[it['files'][c]]
                cam = cams[i:i + 1].to(model.device)
                if D is not None:
                    cam.camera_to_worlds = moved_c2w(cams.camera_to_worlds[i], D, W).unsqueeze(0).to(model.device)
                o = model.get_outputs_for_camera(cam)
                save_full(to_uint8(o['rgb']), fnames[i], out / it['out'] / f'{c}.jpg')
            n += 1
            if n % 20 == 0 or n == len(items):
                print(f'[render] {n}/{len(items)}  {(time.time() - t1) / n:.2f}s/请求(6 相机)', flush=True)
    print(f'[render] 完成 {n} 个请求，总 {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
