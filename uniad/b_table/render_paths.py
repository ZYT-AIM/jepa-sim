"""Resolve rendered views by scene, anchor and pose perturbation."""
import os

CAMS = ('CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')   # = uniad_port.data.CAM_ORDER
NUSC_REAL = '@nusc'


def item_dir(anchor: int, val: float, k: int, fam: str = 'lat') -> str:
    assert fam in ('lat', 'yaw'), f'3DGS 渲染只有横向 / 航向两族：{fam}'
    return f'a{anchor:02d}_{fam}{val:+.1f}/k{k}'


def image_paths(render_root: str, scene_name: str, anchor: int, val: float, k: int, fam: str = 'lat'):
    d = os.path.join(render_root, scene_name, item_dir(anchor, val, k, fam))
    return [os.path.join(d, f'{c}.jpg') for c in CAMS]


def log_image_paths(log_root: str, scene_name: str, orig_paths):
    """A 表：日志位姿渲染图。orig_paths = 该帧 6 路 nuScenes 原图路径（img_metas['filename']，即真图的加载顺序），按相机目录名 + 文件名 stem 映射。"""
    if log_root == NUSC_REAL:
        return list(orig_paths)
    out = []
    for p in orig_paths:
        cam = os.path.basename(os.path.dirname(p))
        assert cam in CAMS, p
        out.append(os.path.join(log_root, scene_name, 'shift_+0.0', cam, os.path.splitext(os.path.basename(p))[0] + '.jpg'))
    return out


def parse_render_roots(render_root: str, specs):
    """--render-root 与 --render-roots tag=path → {臂名: 根目录}（'3dgs' / '3dgs_<tag>'）。"""
    roots = {}
    if render_root:
        roots['3dgs'] = render_root
    for s in specs or []:
        tag, _, path = s.partition('=')
        assert tag and path and tag.replace('_', '').isalnum(), f'--render-roots 格式应为 tag=path：{s!r}'
        assert f'3dgs_{tag}' not in roots, f'重复的 tag：{tag}'
        roots[f'3dgs_{tag}'] = path
    return roots


def is_3dgs_arm(name: str) -> bool:
    return name == '3dgs' or name.startswith('3dgs_')
