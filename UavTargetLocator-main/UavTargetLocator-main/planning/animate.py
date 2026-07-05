"""Mission GIF renderer: PRIORITY-SWEEP simulation over a satellite basemap.

Single responsibility: visualisation I/O. Everything it draws comes from a
finished SimResult; no planning logic lives here.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

import shutil
import subprocess

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from PIL import Image

from .basemap import ATTRIBUTION, Basemap
from .coverage import Point
from .geodesy import LocalFrame, wgs84_to_twd97
from .planner import SimResult

_PHASE_ZH = {
    "transit": "轉場",
    "sweep": "掃描",
    "lock": "鎖定・回報",
    "rth": "返航",
}


def render_mission_gif(
    sim: SimResult,
    frame: LocalFrame,
    basemap: Basemap,
    *,
    flight_poly: list[Point],
    launch_poly: list[Point],
    red_poly: list[Point],
    targets_local: list[Point],
    swath_m: float,
    out_gif: str | Path,
    out_png: str | Path | None = None,
    n_frames: int = 160,
    fps: int = 12,
    hold_s: float = 2.0,
    width_px: int = 880,
) -> Path:
    out_gif = Path(out_gif)

    def to_px(p: Point) -> tuple[float, float]:
        return basemap.to_pixel(*frame.to_wgs84(p[0], p[1]))

    mpp = basemap.meters_per_pixel(frame.anchor_lat)
    half_swath_px = (swath_m / 2.0) / mpp

    # -- figure over the cropped basemap ----------------------------------
    all_px = [to_px(p) for p in flight_poly + launch_poly]
    xs, ys = zip(*all_px)
    pad = 60.0
    x0, x1 = min(xs) - pad, max(xs) + pad
    y0, y1 = min(ys) - pad, max(ys) + pad
    aspect = (y1 - y0) / (x1 - x0)
    dpi = 100
    fig = plt.figure(figsize=(width_px / dpi, width_px * aspect / dpi), dpi=dpi)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_axis_off()
    ax.imshow(np.asarray(basemap.image), interpolation="bilinear")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)  # image rows grow downward

    def draw_poly(poly: list[Point], **kw) -> None:
        px = [to_px(p) for p in poly] + [to_px(poly[0])]
        ax.plot(*zip(*px), **kw)

    draw_poly(flight_poly, color="#ffd400", lw=1.8, label="飛行區域")
    draw_poly(red_poly, color="#ff4040", lw=1.5, ls="--")
    draw_poly(launch_poly, color="#40ff70", lw=1.6)
    ax.fill(
        *zip(*[to_px(p) for p in red_poly]),
        color="#ff3030",
        alpha=0.08,
        zorder=1,
    )

    # target hypotheses: red square + white X, like the actual sign
    for i, tgt in enumerate(targets_local, start=1):
        px, py = to_px(tgt)
        ax.scatter(px, py, marker="s", s=170, c="#d40000", edgecolors="white",
                   linewidths=1.2, zorder=6)
        ax.text(px, py, "X", color="white", fontsize=9, fontweight="bold",
                ha="center", va="center", zorder=7)
        ax.annotate(f"假設點 {i}", (px, py), textcoords="offset points",
                    xytext=(10, -12), color="white", fontsize=8,
                    path_effects=None,
                    bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.45, ec="none"))

    ghost = [to_px(p) for p in sim.planned_path]
    ax.plot(*zip(*ghost), color="white", lw=1.0, ls=(0, (4, 3)), alpha=0.6,
            zorder=3, label="規劃航線")

    ax.text(
        0.995, 0.005, ATTRIBUTION, transform=ax.transAxes, ha="right",
        va="bottom", fontsize=6.5, color="white",
        bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.5, ec="none"),
    )
    ax.text(
        0.005, 0.995,
        "2026 總統盃初賽 — PRIORITY-SWEEP 模擬(10 m/s @ 61 m AGL)",
        transform=ax.transAxes, ha="left", va="top", fontsize=9.5,
        color="white", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.55, ec="none"),
    )

    # -- dynamic artists ----------------------------------------------------
    trail, = ax.plot([], [], color="#00e5ff", lw=2.0, zorder=5)
    drone = ax.scatter([], [], s=60, c="#00e5ff", edgecolors="black",
                       linewidths=0.8, zorder=8, marker="o")
    swaths = PolyCollection([], facecolor="#40ff70", alpha=0.16,
                            edgecolor="none", zorder=2)
    ax.add_collection(swaths)
    hud = ax.text(0.005, 0.005, "", transform=ax.transAxes, ha="left",
                  va="bottom", fontsize=9, color="white", family="sans-serif",
                  bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.55, ec="none"))
    lock_note = ax.text(0, 0, "", fontsize=8.5, color="#b0ffb0",
                        fontweight="bold", zorder=9, ha="left", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.6, ec="none"))
    ring = plt.Circle((0, 0), 0, fill=False, color="#40ff70", lw=2.0, zorder=8)
    ax.add_patch(ring)

    # -- resample the timeline into frames ----------------------------------
    samples = sim.samples or [(0.0, *sim.planned_path[0], "rth")]
    t_end = samples[-1][0]
    times = list(np.linspace(0.0, t_end, max(2, n_frames)))
    times += [t_end] * int(hold_s * fps)
    sample_ts = np.array([s[0] for s in samples])

    lock_event = next((e for e in sim.events if e.kind == "lock"), None)
    detect_event = next((e for e in sim.events if e.kind == "detect"), None)
    lock_text = ""
    if lock_event is not None and sim.found is not None:
        lat, lon = frame.to_wgs84(*sim.found)
        e, n = wgs84_to_twd97(lat, lon)
        lock_text = f"鎖定!回報 TWD97 ({e:.1f}, {n:.1f})"

    # precompute per-sample swath quads for sweep-phase legs
    quads: list[tuple[float, np.ndarray]] = []
    for (t0, xa, ya, ph0), (t1, xb, yb, ph1) in zip(samples, samples[1:]):
        if ph1 != "sweep":
            continue
        pa, pb = to_px((xa, ya)), to_px((xb, yb))
        dx, dy = pb[0] - pa[0], pb[1] - pa[1]
        norm = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / norm * half_swath_px, dx / norm * half_swath_px
        quads.append(
            (
                t1,
                np.array(
                    [
                        (pa[0] + nx, pa[1] + ny),
                        (pb[0] + nx, pb[1] + ny),
                        (pb[0] - nx, pb[1] - ny),
                        (pa[0] - nx, pa[1] - ny),
                    ]
                ),
            )
        )

    def update(fi: int):
        t = times[fi]
        j = int(np.searchsorted(sample_ts, t, side="right"))
        j = max(1, min(j, len(samples)))
        pts = [to_px((s[1], s[2])) for s in samples[:j]]
        trail.set_data([p[0] for p in pts], [p[1] for p in pts])
        drone.set_offsets([pts[-1]])
        swaths.set_verts([q for tq, q in quads if tq <= t])
        phase = samples[j - 1][3]
        hud.set_text(
            f"T+{int(t) // 60:02d}:{int(t) % 60:02d}  階段:{_PHASE_ZH.get(phase, phase)}"
        )
        if detect_event is not None and t >= detect_event.t:
            cx, cy = to_px(detect_event.pos)
            ring.center = (cx, cy)
            ring.radius = half_swath_px * 0.55
            if lock_event is not None and t >= lock_event.t and lock_text:
                lock_note.set_position((cx + 12, cy - 10))
                lock_note.set_text(lock_text)
        return trail, drone, swaths, hud, lock_note, ring

    # Manual frame assembly: adaptive 128-colour palette per frame keeps the
    # intermediate small, then ImageMagick (if present) applies inter-frame
    # differencing — the satellite background is static, so this is where
    # the real size win happens.
    frames_img: list[Image.Image] = []
    for fi in range(len(times)):
        update(fi)
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        frames_img.append(
            Image.fromarray(rgb).quantize(colors=128, method=Image.MEDIANCUT)
        )
    first, *rest = frames_img
    first.save(
        str(out_gif),
        save_all=True,
        append_images=rest,
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )
    _optimize_gif_inplace(out_gif)

    if out_png is not None:
        fig.savefig(str(out_png), dpi=dpi)
    plt.close(fig)
    return out_gif


def _optimize_gif_inplace(gif_path: Path) -> None:
    """Shrink with gifsicle or ImageMagick when available (best effort)."""
    tmp = gif_path.with_suffix(".opt.gif")
    if shutil.which("gifsicle"):
        cmd = ["gifsicle", "-O3", "--colors", "128", str(gif_path), "-o", str(tmp)]
    elif shutil.which("convert"):
        cmd = ["convert", str(gif_path), "-layers", "Optimize", str(tmp)]
    else:
        return
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=600)
        if tmp.exists() and 0 < tmp.stat().st_size < gif_path.stat().st_size:
            tmp.replace(gif_path)
        elif tmp.exists():
            tmp.unlink()
    except (subprocess.SubprocessError, OSError):
        tmp.unlink(missing_ok=True)
