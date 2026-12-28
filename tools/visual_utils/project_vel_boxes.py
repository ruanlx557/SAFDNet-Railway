"""Project VEL 3D labels into image coordinates and compare two Z conventions."""
import argparse

import numpy as np
from PIL import Image

# 复用上一课的读帧函数和服务器绘图设置。点云本身不参与标注框投影。
from check_vel_boxes import DATA, OUT, INK, load_frame
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from pcdet.utils.box_utils import boxes_to_corners_3d


def load_calibration(frame):
    fields = {}
    for line in (DATA / "calib" / f"{frame}.txt").read_text().splitlines():
        key, _, values = line.partition(":")
        if key in ("P2", "Tr_velo_to_cam"):
            fields[key] = np.array(values.split(), dtype=float)

    # 这份 VEL 标定里 P2 有 9 个数。配合 image_undist，按已去畸变图像处理。
    K = fields["P2"].reshape(3, 3)
    T = fields["Tr_velo_to_cam"].reshape(3, 4)
    if not np.isfinite(K).all() or not np.isfinite(T).all() or not np.allclose(K[2], [0, 0, 1]):
        raise ValueError("Invalid VEL calibration")
    return K, T


def project(xyz, K, T):
    # 每一行是一个点。补 1 后转置，让每一列成为 [x, y, z, 1]。
    xyz1 = np.column_stack((xyz, np.ones(len(xyz))))
    camera = T @ xyz1.T
    if np.any(camera[2] <= 0):
        return None  # 这个简易检查工具跳过跨越相机平面或位于相机后面的框

    # 用相机深度做透视除法，得到每个点的像素坐标 [u, v]。
    uvz = K @ camera
    return (uvz[:2] / uvz[2]).T


def compare_centers(items, boxes, K, T, width, height):
    # A 直接使用 JSON 的 z。B 假设 z 是底面高度，中心需要上移半个框高。
    bottom = boxes.copy()
    bottom[:, 2] += bottom[:, 5] / 2
    corners_a = boxes_to_corners_3d(boxes)
    corners_b = boxes_to_corners_3d(bottom)

    rows = []
    for i, item in enumerate(items):
        # 第 0 行是框中心，后面 8 行是角点。
        a = project(np.vstack((boxes[i, :3], corners_a[i])), K, T)
        b = project(np.vstack((bottom[i, :3], corners_b[i])), K, T)
        if a is None or b is None:
            print(f"[WARN] Skip #{item['id']}   Non-positive depth")
            continue
        uv = np.vstack((a, b))
        if (uv.max(0) < 0).any() or (uv.min(0) >= [width, height]).any():
            print(f"[WARN] Skip #{item['id']}   Outside image")
            continue
        rows.append((item, a, b))
    if not rows:
        raise ValueError("No visible boxes to compare")
    return rows


def draw_box(ax, uv, color):
    center, corners = uv[0], uv[1:]
    # 按 box_utils.py 的角点编号，连接底面、顶面和四条竖边。
    for edge in ([0, 1, 2, 3, 0], [4, 5, 6, 7, 4], [0, 4], [1, 5], [2, 6], [3, 7]):
        x, y = corners[edge].T
        ax.plot(x, y, color="#061e33", lw=2.2, alpha=.65)
        ax.plot(x, y, color=color, lw=1.15)
    ax.plot(*center, "o", color=color, ms=7, mec="#061e33", mew=1.25)


def plot(frame, photo, rows):
    # 三幅图使用相同的像素范围，横轴向右，纵轴向下。
    uv = np.vstack([points for _, a, b in rows for points in (a, b)])
    left, top = np.maximum(uv.min(0) - 45, 0)
    right, base = np.minimum(uv.max(0) + 45, photo.size)
    colors = ["#3fffe1", "#ffb637", "#ff80c8", "#7ab5ff", "#d5ff64"]
    height = 4.5 * np.clip((base - top) / (right - left), .45, 1.5)
    fig, axes = plt.subplots(1, 3, figsize=(15, height + 2.55))
    fig.subplots_adjust(left=.053, right=.985, bottom=.95 / (height + 2.55),
                        top=1 - 1.6 / (height + 2.55), wspace=.10)
    fig.suptitle("VEL   /   3D box projection", x=.053, y=.97, ha="left",
                 fontsize=19, color=INK, weight="bold")
    fig.text(.053, 1 - .73 / (height + 2.55), f"TRAIN    {frame}     |     JSON labels",
             fontsize=11, color=INK)
    legend = []
    for i, (item, a, b) in enumerate(rows):
        color = colors[i % len(colors)]
        draw_box(axes[1], a, color)
        draw_box(axes[2], b, color)
        legend.append(Line2D([], [], marker="o", linestyle="", color=color, mec=INK,
                             markersize=9, label=f"#{item['id']}  {item['label']}"))
    fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(.987, .97),
               ncol=min(5, len(rows)), frameon=False, labelcolor=INK, handletextpad=.2)
    for i, (ax, title) in enumerate(zip(axes, ["Camera", "A    Z as center", "B    Z as bottom"])):
        ax.imshow(photo, interpolation="nearest")
        ax.set(xlim=(left, right), ylim=(base, top), xlabel="u (px)")
        ax.tick_params(labelleft=(i == 0), colors=INK)
        ax.set_title(title, color=INK, weight="bold", pad=10)
    axes[0].set_ylabel("v (px)")
    fig.text(.053, .03, "Dots mark projected 3D centers.   Each wireframe joins 8 corners with 12 edges.",
             color="#48627a", fontsize=10)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{frame}_projection.png"
    n = 1
    while path.exists():
        n += 1
        path = OUT / f"{frame}_projection_{n}.png"
    with path.open("xb") as f:
        fig.savefig(f, format="png", dpi=150)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=2, help="Zero-based row in train.txt")
    args = parser.parse_args()
    frame, _, items, boxes = load_frame(args.index)
    K, T = load_calibration(frame)
    with Image.open(DATA / "image_undist" / f"{frame}.png") as photo:
        print(f"[INFO] TRAIN   {frame}   {photo.width} x {photo.height} px")
        rows = compare_centers(items, boxes, K, T, *photo.size)
        print("PROJECTED CENTERS (px)")
        print("  ID  Label           A u      A v      B u      B v")
        for item, a, b in rows:
            print(f"{item['id']:>4}  {item['label']:<10}"
                  f"{a[0,0]:9.2f}{a[0,1]:9.2f}{b[0,0]:9.2f}{b[0,1]:9.2f}")
        path = plot(frame, photo, rows)
    print(f"[SAVE] {path}")
    print("[INFO] REVIEW_REQUIRED   Compare box placement with the camera view")


if __name__ == "__main__":
    main()
