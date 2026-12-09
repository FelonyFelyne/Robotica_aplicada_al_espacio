"""Funciones de graficación (Matplotlib, backend Agg) para las figuras del libro."""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

COL = dict(cuerpo="#37474F", pata=["#1565C0", "#2E7D32", "#EF6C00", "#6A1B9A"], pared="#CFD8DC",
           ancla="#C62828", eje_x="#C62828", eje_y="#2E7D32", eje_z="#1565C0", libre="#90A4AE")

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})


def P(p):
    """Mundo (x, y, z con +z hacia la pared) -> coordenadas de dibujo (x, distancia a la pared, y)."""
    p = np.asarray(p)
    return np.array([p[0], -p[2], p[1]])


def _equal3d(ax, c, r):
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))


def _wall(ax, xlim, zlim):
    X = [xlim[0], xlim[1], xlim[1], xlim[0]]
    Z = [zlim[0], zlim[0], zlim[1], zlim[1]]
    ax.add_collection3d(Poly3DCollection([list(zip(X, [0] * 4, Z))], facecolor=COL["pared"], alpha=0.35, edgecolor="#90A4AE"))


def _body(ax, T_WB, side, thick):
    s, t = side / 2, thick / 2
    v = np.array([[sx * s, sy * s, sz * t] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    v = (T_WB[:3, :3] @ v.T).T + T_WB[:3, 3]
    vp = np.array([P(x) for x in v])
    idx = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    ax.add_collection3d(Poly3DCollection([vp[i] for i in idx], facecolor=COL["cuerpo"], alpha=0.85, edgecolor="k", linewidth=0.5))


def draw_robot(ax, robot, T_WB, q, anchors=None, wall=True, lw=3.0, view=(18, -62), radius=0.9, center=None):
    """Dibuja cuerpo + 4 patas (polilínea de orígenes de los marcos DH) + anclajes + pared."""
    c = np.array([0.0, 0.0, 0.0]) if center is None else np.asarray(center)
    if wall:
        _wall(ax, (c[0] - 1.2, c[0] + 1.2), (c[1] - 1.2, c[1] + 1.2))
    _body(ax, T_WB, robot.body.side, robot.body.thickness)
    for i in range(4):
        pts = np.array([P(T[:3, 3]) for T in robot.limb_frames_world(T_WB, i, q[i])])
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-o", color=COL["pata"][i], lw=lw, ms=3.5)
        ax.text(*(pts[0] + [0, 0.0, 0.05]), f"{i + 1}", color=COL["pata"][i], fontsize=9, weight="bold")
    if anchors is not None:
        for a in anchors:
            if a is not None:
                pa = P(a[:3, 3])
                ax.scatter(*pa, marker="s", s=38, color=COL["ancla"], zorder=5)
    cc = P([c[0], c[1], -0.25])
    _equal3d(ax, cc, radius)
    ax.set_xlabel("x [m]"); ax.set_ylabel("distancia a la pared [m]"); ax.set_zlabel("y [m]")
    ax.view_init(*view)


def draw_limb_frames(ax, limb, q, scale=0.09):
    """Marcos DH 0..6 de una pata (en su propio marco 0): ejes x (rojo), y (verde), z (azul)."""
    Ts = limb.frames(q)
    pts = np.array([T[:3, 3] for T in Ts])
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-", color="#455A64", lw=4, alpha=0.85)
    for k, T in enumerate(Ts):
        o = T[:3, 3]
        for col, j in (("eje_x", 0), ("eje_y", 1), ("eje_z", 2)):
            d = T[:3, j] * scale
            ax.plot([o[0], o[0] + d[0]], [o[1], o[1] + d[1]], [o[2], o[2] + d[2]], color=COL[col], lw=1.4)
        off = T[:3, 2] * scale * 1.25 + T[:3, 0] * 0.0
        ax.text(*(o + off), f"{k}", fontsize=9, weight="bold", color="k")
    ax.scatter(*pts.T, color="k", s=10)
    c = pts.mean(axis=0)
    _equal3d(ax, c, 0.55)
    ax.set_xlabel("x$_0$"); ax.set_ylabel("y$_0$"); ax.set_zlabel("z$_0$")
    ax.view_init(24, -58)


def draw_wall_view(ax, robot, T_WB, q, anchors, title="", span=1.25):
    """Vista frontal (plano de la pared): cuerpo, patas proyectadas y anclajes."""
    s = robot.body.side / 2
    sq = np.array([[s, s], [-s, s], [-s, -s], [s, -s], [s, s]]) + T_WB[:2, 3]
    ax.fill(sq[:, 0], sq[:, 1], color=COL["cuerpo"], alpha=0.85)
    for i in range(4):
        pts = np.array([T[:3, 3] for T in robot.limb_frames_world(T_WB, i, q[i])])
        ax.plot(pts[:, 0], pts[:, 1], "-o", color=COL["pata"][i], lw=2.2, ms=2.5)
    for i, a in enumerate(anchors):
        if a is not None:
            ax.scatter(*a[:2, 3], marker="s", s=34, color=COL["ancla"], zorder=5)
    ax.set_aspect("equal"); ax.set_xlim(-span, span); ax.set_ylim(-span * 0.9, span * 1.35)
    ax.set_title(title, fontsize=9); ax.grid(alpha=0.25)
    ax.tick_params(labelsize=7)
