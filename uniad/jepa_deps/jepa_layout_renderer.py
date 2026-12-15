"""Render projected map lines and filled object boxes."""
import cv2
import numpy as np

_LANE_TYPE_COLORS_BGR = {
    -1: (255, 255, 255),
    0: (0, 192, 192),
    1: (51, 153, 51),
    2: (0, 192, 192),
    3: (51, 153, 51),
    4: (0, 192, 192),
    5: (0, 192, 192),
    6: (0, 192, 192),
    7: (0, 192, 192),
    8: (0, 128, 255),
    9: (0, 192, 192),
    10: (0, 192, 192),
    11: (51, 153, 51),
    12: (0, 192, 192),
}
_BORDER_TYPE_COLORS_BGR = {
    -1: (255, 255, 255),
    0: (0, 0, 255),
    1: (0, 0, 255),
    2: (255, 0, 128),
    3: (255, 0, 128),
    4: (0, 128, 255),
    5: (0, 0, 0),
    6: (51, 153, 51),
    7: (255, 0, 0),
}


# color_list[label] 是 RGB，cv2 画的时候做了 [::-1]，这里直接存 BGR。
# 下标 = gt_labels_3d / pred_labels 的 9 类编号（data_utils.subtype_to_8cls_mapping）。
# 0 car, 1 ped, 2 cyc, 3 bus, 4 truck, 5 cone, 6 tricycle, 7 charging, 8 dontcare。
_BOX_COLOR_BGR = {
    0: (0, 140, 255),
    1: (0, 225, 0),
    2: (255, 0, 0),
    3: (0, 255, 255),
    4: (255, 0, 255),
    5: (255, 255, 0),
    6: (255, 255, 255),
    7: (128, 128, 128),
    8: (0, 69, 255),
}
_BOX_COLOR_FALLBACK_BGR = (255, 255, 255)


_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
]


def _box_corners_ego(boxes: np.ndarray) -> np.ndarray:
    """(N,7) [x,y,z,l,w,h,yaw] -> (N,8,3) 角点, 顶点顺序按 _EDGES 索引
    (0-3 底面, 4-7 顶面)。"""
    x, y, z, l, w, h, yaw = boxes.T
    dx = np.stack([l, l, -l, -l], axis=1) / 2  # (N,4)
    dy = np.stack([-w, w, w, -w], axis=1) / 2
    cos_y, sin_y = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    cx = x[:, None] + dx * cos_y - dy * sin_y
    cy = y[:, None] + dx * sin_y + dy * cos_y
    z_bot = np.broadcast_to((z - h / 2)[:, None], cx.shape)
    z_top = np.broadcast_to((z + h / 2)[:, None], cx.shape)
    bottom = np.stack([cx, cy, z_bot], axis=2)  # (N,4,3)
    top = np.stack([cx, cy, z_top], axis=2)
    return np.concatenate([bottom, top], axis=1)  # (N,8,3)


def _fill_box_color_pinhole(img, corners_cam, K, color, near_clip, w_img, h_img):
    """填充 BGR 三元色而非标量权重（供 ``render_filled`` 用）。"""
    z = corners_cam[:, 2]
    valid = z > near_clip
    if valid.sum() < 3:
        return
    uv = K @ corners_cam[valid].T
    uv = (uv[:2] / np.clip(uv[2:3], 1e-6, None)).T
    bound = 8 * max(w_img, h_img)
    uv = np.clip(uv, -bound, bound)
    hull = cv2.convexHull(uv.astype(np.float32))
    cv2.fillConvexPoly(img, hull.astype(np.int32), color)


def _fill_box_color_fisheye(img, corners_cam, K, color, segments, near_clip):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    pts_uv = []
    for i, j in _EDGES:
        p_i, p_j = corners_cam[i], corners_cam[j]
        if p_i[2] <= near_clip and p_j[2] <= near_clip:
            continue
        t = np.linspace(0.0, 1.0, segments + 1)[:, None]
        pts = p_i[None, :] * (1 - t) + p_j[None, :] * t
        valid = pts[:, 2] > near_clip
        if not valid.any():
            continue
        r = np.clip(np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2), 1e-6, None)
        theta = np.arctan2(r, pts[:, 2])
        u = fx * theta * pts[:, 0] / r + cx
        v = fy * theta * pts[:, 1] / r + cy
        pts_uv.append(np.stack([u, v], axis=1)[valid])
    if not pts_uv:
        return
    all_pts = np.concatenate(pts_uv, axis=0)
    if all_pts.shape[0] < 3:
        return
    hull = cv2.convexHull(all_pts.astype(np.float32))
    cv2.fillPoly(img, [hull.astype(np.int32)], color)


def render_filled(
    boxes,
    K,
    imu2cam,
    image_size,
    cam_model='pinhole',
    color=(255, 255, 255),
    near_clip=0.1,
    fisheye_segments=9,
    canvas=None,
) -> np.ndarray:
    """Fill projected box silhouettes from far to near, using one BGR color or one per box."""
    if cam_model not in ('pinhole', 'fisheye'):
        raise ValueError(f'unknown cam_model: {cam_model!r}')
    h_img, w_img = image_size
    img = canvas if canvas is not None else np.zeros((h_img, w_img, 3), dtype=np.uint8)

    boxes = np.zeros((0, 7)) if boxes is None else np.asarray(boxes, dtype=np.float64)
    if boxes.shape[0] == 0:
        return img

    K = np.asarray(K, dtype=np.float64)
    imu2cam = np.asarray(imu2cam, dtype=np.float64)
    colors = np.broadcast_to(np.asarray(color), (boxes.shape[0], 3))

    corners_ego = _box_corners_ego(boxes)  # (N,8,3)
    corners_h = np.concatenate([corners_ego, np.ones((*corners_ego.shape[:2], 1))], axis=2)
    corners_cam = np.einsum('ij,nkj->nki', imu2cam, corners_h)[..., :3]  # (N,8,3)

    order = np.argsort(-corners_cam[:, :, 2].mean(axis=1))  # 深度降序: 远->近, 近处后画覆盖远处
    fill = _fill_box_color_fisheye if cam_model == 'fisheye' else _fill_box_color_pinhole
    for n in order:
        col = tuple(int(c) for c in colors[n])
        if cam_model == 'fisheye':
            fill(img, corners_cam[n], K, col, fisheye_segments, near_clip)
        else:
            fill(img, corners_cam[n], K, col, near_clip, w_img, h_img)
    return img


def _draw_polyline_pinhole(img, pts_cam, K, color, thickness, near_clip, w_img, h_img):
    """逐点折线版 ``_draw_box_pinhole``: 边 = 相邻点对, 而不是固定的 12 条 box 棱边。
    裁剪规则(相机后方跳过、数值爆炸跳过)与 ``_draw_box_pinhole`` 完全一致, 单独实现
    (而不是让两者共用一份代码)是为了不改动已在真实 checkpoint/数据上验证过的 box 渲染路径。"""
    z = pts_cam[:, 2]
    if (z <= near_clip).all():
        return
    uv = K @ pts_cam.T
    uv = uv[:2] / np.clip(uv[2:3], 1e-6, None)
    for i in range(len(pts_cam) - 1):
        j = i + 1
        if z[i] <= near_clip or z[j] <= near_clip:
            continue
        if np.abs(uv[:, [i, j]]).max() > 8 * max(w_img, h_img):
            continue
        p1 = (round(uv[0, i]), round(uv[1, i]))
        p2 = (round(uv[0, j]), round(uv[1, j]))
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


def _draw_polyline_fisheye(img, pts_cam, K, color, thickness, segments, near_clip):
    """逐点折线版 ``_draw_box_fisheye``: 边 = 相邻点对。等距投影公式、逐边等分插值裁剪
    与 ``_draw_box_fisheye`` 完全一致, 理由同 ``_draw_polyline_pinhole``。"""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    for i in range(len(pts_cam) - 1):
        p_i, p_j = pts_cam[i], pts_cam[i + 1]
        if p_i[2] <= near_clip and p_j[2] <= near_clip:
            continue
        t = np.linspace(0.0, 1.0, segments + 1)[:, None]
        pts = p_i[None, :] * (1 - t) + p_j[None, :] * t  # (segments+1, 3)
        valid = pts[:, 2] > near_clip
        if not valid.any():
            continue
        r = np.clip(np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2), 1e-6, None)
        theta = np.arctan2(r, pts[:, 2])
        u = fx * theta * pts[:, 0] / r + cx
        v = fy * theta * pts[:, 1] / r + cy
        line_pts = np.stack([u, v], axis=1)[valid].astype(np.int32)
        if line_pts.shape[0] >= 2:
            cv2.polylines(img, [line_pts], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)


def render_lane_wireframe(
    lane_polys,
    lane_labels,
    border_polys,
    border_labels,
    K,
    imu2cam,
    image_size,
    cam_model='pinhole',
    thickness=2,
    fisheye_segments=9,
    near_clip=0.1,
    canvas=None,
) -> np.ndarray:
    """把 ego 系车道折线(lane/border)渲染成线框图, 与 ``render_wireframe`` 是同一套
    投影公式(见文件头), 只是边 = 折线里相邻的点对而不是 box 的 12 条棱边。

    Args:
        lane_polys / border_polys: (N, pt_num, 3) array-like, ego(imu) 系, 来自
            ``GenLanePoly3D`` 产出的 ``gt_lane_polys``/``gt_border_polys``。为空/None
            时该组直接跳过, 不抛异常。
        lane_labels / border_labels: (N,) 每条折线的类型 code(``gt_..._polys_labels``),
            按 ``_LANE_TYPE_COLORS_BGR``/``_BORDER_TYPE_COLORS_BGR`` 上色, 未知/负值兜底白色。
        K / imu2cam / image_size / cam_model / near_clip / fisheye_segments: 同 ``render_wireframe``。
        canvas: 若给定则原地画在此图上((H,W,3) uint8, 通常是已画好车道线、还要再叠 box 的画布,
            或反过来先画车道再叠 box), 否则新建全黑画布。
    Returns:
        (H, W, 3) uint8。
    """
    if cam_model not in ('pinhole', 'fisheye'):
        raise ValueError(f'unknown cam_model: {cam_model!r}')
    h_img, w_img = image_size
    img = canvas if canvas is not None else np.zeros((h_img, w_img, 3), dtype=np.uint8)

    K = np.asarray(K, dtype=np.float64)
    imu2cam = np.asarray(imu2cam, dtype=np.float64)
    draw = _draw_polyline_fisheye if cam_model == 'fisheye' else _draw_polyline_pinhole

    for polys, labels, color_table in (
        (lane_polys, lane_labels, _LANE_TYPE_COLORS_BGR),
        (border_polys, border_labels, _BORDER_TYPE_COLORS_BGR),
    ):
        if polys is None or len(polys) == 0:
            continue
        polys = np.asarray(polys, dtype=np.float64)  # (N, pt_num, 3)
        n_inst = polys.shape[0]
        labels = np.full(n_inst, -1, dtype=np.int64) if labels is None else np.asarray(labels).reshape(-1)

        pts_h = np.concatenate([polys, np.ones((*polys.shape[:2], 1))], axis=2)
        pts_cam = np.einsum('ij,nkj->nki', imu2cam, pts_h)[..., :3]  # (N, pt_num, 3)

        for n in range(n_inst):
            if polys[n].shape[0] < 2:
                continue
            label = int(labels[n]) if n < len(labels) else -1
            color = color_table.get(label, color_table[-1])
            if cam_model == 'fisheye':
                draw(img, pts_cam[n], K, color, thickness, fisheye_segments, near_clip)
            else:
                draw(img, pts_cam[n], K, color, thickness, near_clip, w_img, h_img)
    return img


def box_colors_bgr(n: int, labels, fallback=_BOX_COLOR_FALLBACK_BGR) -> np.ndarray:
    """Convert class labels to BGR colors."""
    colors = np.empty((n, 3), np.uint8)
    colors[:] = fallback
    if labels is None or n == 0:
        return colors
    labs = np.asarray(labels).reshape(-1)
    for i in range(min(n, labs.shape[0])):
        lab = int(labs[i])
        colors[i] = _BOX_COLOR_BGR.get(lab, _BOX_COLOR_BGR[8])
    return colors


def _draw_box_pinhole(img, corners_cam, K, color, thickness, near_clip, w_img, h_img):
    z = corners_cam[:, 2]
    if (z <= near_clip).all():
        return
    uv = K @ corners_cam.T
    uv = uv[:2] / np.clip(uv[2:3], 1e-6, None)
    for i, j in _EDGES:
        # 跳过相机后方的端点, 以及离图像过远的投影(避免数值爆炸的乱线),

        if z[i] <= near_clip or z[j] <= near_clip:
            continue
        if np.abs(uv[:, [i, j]]).max() > 8 * max(w_img, h_img):
            continue
        p1 = (round(uv[0, i]), round(uv[1, i]))
        p2 = (round(uv[0, j]), round(uv[1, j]))
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


def _draw_box_fisheye(img, corners_cam, K, color, thickness, segments, near_clip):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    for i, j in _EDGES:
        p_i, p_j = corners_cam[i], corners_cam[j]
        if p_i[2] <= near_clip and p_j[2] <= near_clip:
            continue
        t = np.linspace(0.0, 1.0, segments + 1)[:, None]
        pts = p_i[None, :] * (1 - t) + p_j[None, :] * t  # (segments+1, 3)
        valid = pts[:, 2] > near_clip
        if not valid.any():
            continue
        r = np.clip(np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2), 1e-6, None)
        theta = np.arctan2(r, pts[:, 2])
        u = fx * theta * pts[:, 0] / r + cx
        v = fy * theta * pts[:, 1] / r + cy
        line_pts = np.stack([u, v], axis=1)[valid].astype(np.int32)
        if line_pts.shape[0] >= 2:
            cv2.polylines(img, [line_pts], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)


def render_wireframe(
    boxes,
    K,
    imu2cam,
    image_size,
    cam_model='pinhole',
    color=(255, 255, 255),
    thickness=2,
    fisheye_segments=9,
    near_clip=0.1,
    canvas=None,
) -> np.ndarray:
    """Draw projected box edges on a camera image."""
    if cam_model not in ('pinhole', 'fisheye'):
        raise ValueError(f'unknown cam_model: {cam_model!r}')
    h_img, w_img = image_size
    img = canvas if canvas is not None else np.zeros((h_img, w_img, 3), dtype=np.uint8)

    boxes = np.zeros((0, 7)) if boxes is None else np.asarray(boxes, dtype=np.float64)
    if boxes.shape[0] == 0:
        return img

    K = np.asarray(K, dtype=np.float64)
    imu2cam = np.asarray(imu2cam, dtype=np.float64)
    colors = np.broadcast_to(np.asarray(color), (boxes.shape[0], 3))

    corners_ego = _box_corners_ego(boxes)  # (N,8,3)
    corners_h = np.concatenate([corners_ego, np.ones((*corners_ego.shape[:2], 1))], axis=2)
    corners_cam = np.einsum('ij,nkj->nki', imu2cam, corners_h)[..., :3]  # (N,8,3)

    draw_box = _draw_box_fisheye if cam_model == 'fisheye' else _draw_box_pinhole
    for n in range(boxes.shape[0]):
        col = tuple(int(c) for c in colors[n])
        if cam_model == 'fisheye':
            draw_box(img, corners_cam[n], K, col, thickness, fisheye_segments, near_clip)
        else:
            draw_box(img, corners_cam[n], K, col, thickness, near_clip, w_img, h_img)
    return img


if __name__ == '__main__':
    cols = box_colors_bgr(4, [0, 1, -1, 99])
    assert tuple(cols[0]) == (0, 140, 255) and tuple(cols[1]) == (0, 225, 0)
    assert tuple(cols[2]) == tuple(cols[3]) == (0, 69, 255)
    assert np.all(box_colors_bgr(2, None) == 255)
    K = np.array([[200.0, 0, 40], [0, 200.0, 40], [0, 0, 1]])
    box = np.array([[0, 0, 8, 2, 2, 2, 0]])
    img = render_wireframe(box, K, np.eye(4), (80, 80), color=box_colors_bgr(1, [0]))
    assert (img == np.array((0, 140, 255), np.uint8)).all(axis=2).any()
    assert not (img == 255).all(axis=2).any()
    print('[box color] car/ped/dontcare/fallback + pinhole paint: PASS')
