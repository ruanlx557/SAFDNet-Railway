"""Read one vel training frame and compare two possible Z conventions on CPU."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path("/data1/rlx")
DATA = ROOT / "cleaned/vel/xiongan_clean_6350"
SPLIT = ROOT / "processed/vel/6350/splits/train.txt"
OUT = ROOT / "results/SAFDNet/vel/6350/data_check"
os.environ["MPLCONFIGDIR"] = str(ROOT / "envs/tmp/mpl_safdnet")

import matplotlib
matplotlib.use("Agg")  # 无需桌面的 SSH 服务器
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
from pcdet.utils.box_utils import boxes_to_corners_3d

INK, GRID = "#142d46", "#dce4ec"
TEAL, ORANGE, BLUE, GRAY = "#00817d", "#d65713", "#7155c4", "#abbac7"


def load_frame(index):
    # 1. 从原始划分中选帧，不使用其他模型的重编号。
    frames = SPLIT.read_text(encoding="utf-8-sig").splitlines()
    if not 0 <= index < len(frames):
        raise ValueError(f"Use --index 0 to {len(frames) - 1}")
    frame = frames[index]
    with (DATA / "velodyne" / f"{frame}.pcd").open("rb") as f:
        header = {}
        for line in f:
            words = line.decode("ascii").split()
            if words:
                header[words[0]] = words[1:]
                if words[0] == "DATA":
                    break
        expected = {"FIELDS": ["x", "y", "z"], "SIZE": ["4"] * 3,
                    "COUNT": ["1"] * 3, "TYPE": ["F"] * 3, "DATA": ["binary"]}
        if any(header.get(key) != value for key, value in expected.items()):
            raise ValueError("Expected binary XYZ float32 PCD")
        points = np.fromfile(f, dtype="<f4").reshape(int(header["POINTS"][0]), 3)

    items = json.loads((DATA / "label_json_undist" / f"{frame}_vel.json").read_text(encoding="utf-8-sig"))
    if not items:
        raise ValueError(f"{frame} has no labels. Choose another training index.")
    keys = ("x", "y", "z", "l", "w", "h", "yaw")
    boxes = np.array([[obj["3dbox_in_vel"][k] for k in keys] for obj in items], dtype=np.float32)
    if not np.isfinite(boxes).all() or np.any(boxes[:, 3:6] <= 0):
        raise ValueError("Invalid box coordinates or sizes")
    return frame, points, items, boxes


def compare(points, boxes):
    # 2. 两种假设都转成 OpenPCDet 的几何中心格式，仅调整 Z。
    other = boxes.copy()
    other[:, 2] += other[:, 5] / 2
    masks = [points_in_boxes_cpu(points, b).astype(bool) for b in (boxes, other)]
    corners = [boxes_to_corners_3d(b) for b in (boxes, other)]
    return masks, corners


def plot(frame, points, items, masks, corners):
    # 3. 使用同一片局部区域。颜色由完整 XYZ 判定，画图时才裁剪。
    all_corners = np.concatenate(corners).reshape(-1, 3)
    low = all_corners.min(0) - [0.8, 0.55, 0.4]
    high = all_corners.max(0) + [0.8, 0.55, 0.7]
    crop = ((points >= low) & (points <= high)).all(1)
    xyz = points[crop]
    a, b = (m.any(axis=0)[crop] for m in masks)
    groups = [(~(a | b), GRAY, "Outside both", 4), (a & b, TEAL, "Both", 10),
              (a & ~b, ORANGE, "Center only", 12), (b & ~a, BLUE, "Bottom only", 12)]

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": GRID})
    fig = plt.figure(figsize=(12, 12), facecolor="white")
    fig.text(.06, .958, "VEL   /   Box height check", fontsize=21, weight="bold")
    fig.text(.06, .928, f"TRAIN    {frame}      |      {len(points):,} points      |      "
             f"{len(xyz):,} shown in local crop", fontsize=11)
    legend = [Line2D([], [], marker="o", linestyle="", color=c, label=t, markersize=7)
              for _, c, t, _ in groups]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.045, .918),
               ncol=4, frameon=False, columnspacing=2, handletextpad=.3)

    def panel(pos, x, y, title):
        ax = fig.add_axes(pos)
        ax.set(xlim=(low[x], high[x]), ylim=(low[y], high[y]),
               xlabel="XYZ"[x] + " (m)", ylabel="XYZ"[y] + " (m)")
        ax.set_aspect("equal")
        ax.set_title(title, weight="bold", fontsize=12, pad=12)
        ax.set_axisbelow(True)
        ax.grid(color=GRID, linewidth=.6)
        for mask, color, _, size in groups:
            ax.scatter(xyz[mask, x], xyz[mask, y], s=size, c=color, linewidths=0)
        return ax

    # 4. Y-Z 正投影，两个面板共用完全相同的坐标范围。
    for j, title in enumerate(["A    Z as center", "B    Z as bottom"]):
        ax = panel([.07 + .49*j, .495, .39, .355], 1, 2, title)
        for item, box, inside in zip(items, corners[j], masks[j]):
            y, z = box.min(0)[1:]
            w, h = np.ptp(box, axis=0)[1:]
            ax.add_patch(Rectangle((y, z), w, h, fill=False, edgecolor=INK, lw=1.5))
            ax.annotate(f"#{item['id']}  {item['label']}\n{inside.sum()} pts",
                        (y+w/2, z+h), xytext=(0, 5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9, weight="bold",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=.86, pad=1))

    # 5. BEV 中两种框完全重合。箭头指向框的局部 +X 轴。
    ax = panel([.07, .076, .39, .325], 0, 1, "Top view    /    both hypotheses")
    for item, box in zip(items, corners[0]):
        ring = box[[0, 1, 2, 3, 0]]
        ax.plot(ring[:, 0], ring[:, 1], c=INK, lw=1.5)
        center = box.mean(0)
        front = box[:2].mean(0)
        ax.annotate("", front[:2], center[:2], arrowprops=dict(arrowstyle="->", color=INK, lw=1.6))
        ax.text(box[:, 0].max()+.06, center[1], f"#{item['id']}", weight="bold", va="center")

    ax = fig.add_axes([.51, .047, .48, .385], projection="3d")
    ax.set_title("3D view    /    A", weight="bold", fontsize=12, y=.99)
    ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]),
           xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
    ax.set_box_aspect(high-low)
    ax.view_init(elev=17, azim=-27)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((.97, .98, .99, 1))
    ax.grid(False)
    for mask, color, _, size in groups:
        ax.scatter(*xyz[mask].T, s=size*.72, c=color, linewidths=0, depthshade=False)
    for item, box in zip(items, corners[0]):
        for edge in [[0,1,2,3,0], [4,5,6,7,4], [0,4], [1,5], [2,6], [3,7]]:
            ax.plot(*box[edge].T, color=INK, lw=1.1)
        label = box[4:].mean(0)
        label[2] += .065 * (high[2] - low[2])
        ax.text(*label, f"#{item['id']}", ha="center", weight="bold",
                bbox=dict(facecolor="white", edgecolor="none", alpha=.82, pad=.6))
    fig.text(.06, .018, "Arrows show box heading.  Point colors use 3D membership.  All boxes come from JSON labels.",
             fontsize=10, color="#48627a")
    OUT.mkdir(parents=True, exist_ok=True)
    # 每次保留独立结果，避免覆盖以前的检查图。
    path = OUT / f"{frame}_z_check.png"
    n = 1
    while path.exists():
        n += 1
        path = OUT / f"{frame}_z_check_{n}.png"
    with path.open("xb") as f:
        fig.savefig(f, format="png", dpi=160)
    plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=0, help="Zero-based row in train.txt")
    args = parser.parse_args()
    frame, points, items, boxes = load_frame(args.index)
    masks, corners = compare(points, boxes)
    print(f"[INFO] {frame}   {len(points)} points")
    print("  ID  Label        Center   Bottom   A only   B only")
    for item, a, b in zip(items, *masks):
        print(f"{item['id']:>4}  {item['label']:<11}{a.sum():>8}{b.sum():>9}"
              f"{(a & ~b).sum():>9}{(b & ~a).sum():>9}")
    path = plot(frame, points, items, masks, corners)
    print(f"[SAVE] {path}")
    print("[INFO] REVIEW_REQUIRED   Check box placement and heading")
