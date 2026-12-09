"""Funciones de graficación (Matplotlib, backend Agg) para las figuras del libro. Mundo con +z hacia arriba."""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

COL = dict(estructura="#CFD8DC", borde="#78909C", brazo="#1565C0", brazo2="#EF6C00", ancla="#C62828",
           libre="#2E7D32", cubo_dep="#EF6C00", cubo_sitio="#2E7D32", eje_x="#C62828", eje_y="#2E7D32",
           eje_z="#1565C0", gris="#90A4AE", ppal=["#1565C0", "#2E7D32", "#EF6C00", "#6A1B9A", "#C62828", "#00838F", "#5D4037"])

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})

_FACES = {(1, 0, 0): [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], (-1, 0, 0): [(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)],
          (0, 1, 0): [(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)], (0, -1, 0): [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
          (0, 0, 1): [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], (0, 0, -1): [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]}


def equal3d(ax, c, r):
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))


def fit3d(ax, pts, pad=0.15):
    """Ajusta los límites a la nube de puntos `pts` con escala igual en los tres ejes (sin cubo vacío)."""
    P = np.asarray(pts, float).reshape(-1, 3)
    lo, hi = P.min(0) - pad, P.max(0) + pad
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(hi - lo))


def draw_cell(ax, cell, pitch, color, alpha=0.9, edge="k", lw=0.5, faces=None):
    for n, f in _FACES.items():
        if faces is not None and n not in faces:
            continue
        v = [(np.asarray(cell) + np.array(p)) * pitch for p in f]
        ax.add_collection3d(Poly3DCollection([v], facecolor=color, alpha=alpha, edgecolor=edge, linewidth=lw))


def draw_lattice(ax, lat, color=None, alpha=0.55):
    """Dibuja solo las caras expuestas de la estructura."""
    for c in lat.cells:
        exp = [n for n in _FACES if (c[0] + n[0], c[1] + n[1], c[2] + n[2]) not in lat.cells]
        draw_cell(ax, c, lat.pitch, color or COL["estructura"], alpha, COL["borde"], 0.4, exp)


def arm_points(robot, T_W0, q):
    Ts = robot.frames_world(T_W0, q)
    return np.array([Ts[0][:3, 3], Ts[1][:3, 3], Ts[3][:3, 3], Ts[5][:3, 3], Ts[7][:3, 3]])


def draw_arm(ax, robot, T_W0, q, color=None, lw=3.0, alpha=1.0, hubs=True):
    """Placa base - hombro - codo - muñeca - placa libre."""
    P = arm_points(robot, T_W0, q)
    c = color or COL["brazo"]
    ax.plot(*P.T, "-", color=c, lw=lw, alpha=alpha, solid_capstyle="round")
    if hubs:
        ax.plot(*P[[1, 3]].T, "o", color=c, ms=lw * 1.6, alpha=alpha)          # hombro y muñeca
        ax.plot(*P[[2]].T, "o", color="white", mec=c, ms=lw * 1.6, alpha=alpha)  # codo
        ax.plot(*P[[0]].T, "s", color=COL["ancla"], ms=lw * 1.5, alpha=alpha)    # base anclada
        ax.plot(*P[[4]].T, "s", color=COL["libre"], ms=lw * 1.5, alpha=alpha)    # extremo libre
    return P


def draw_frames(ax, Ts, scale=0.12, labels=True):
    for i, T in enumerate(Ts):
        o = T[:3, 3]
        for col, a in (("eje_x", 0), ("eje_y", 1), ("eje_z", 2)):
            ax.plot(*np.array([o, o + scale * T[:3, a]]).T, color=COL[col], lw=1.2)
        if labels:
            ax.text(*(o + (0.05 + 0.035 * (i % 3)) * T[:3, 2] + (0.04 - 0.05 * (i % 2)) * T[:3, 0] + 0.03 * (i % 3 - 1) * T[:3, 1]), str(i), fontsize=8, weight="bold")


def draw_ports(ax, lat, ports, color="#C62828", ms=4):
    for p in ports:
        ax.plot(*lat.node_pos(p.node), "o", color=color, ms=ms)
