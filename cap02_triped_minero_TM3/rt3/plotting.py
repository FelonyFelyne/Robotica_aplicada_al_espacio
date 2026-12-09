"""Funciones de dibujo (Matplotlib, backend Agg) para las figuras del libro.

Convención de dibujo: se usan directamente las coordenadas del mundo (x, y, z) con z hacia afuera de la
superficie (hacia arriba en la figura). Los colores de las articulaciones siguen el esquema del capítulo:
guiñada = azul, cabeceo de cadera = magenta, cabeceo de rodilla = cian.
"""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

COL = dict(cuerpo="#455A64", pata=["#1565C0", "#2E7D32", "#EF6C00"], suelo="#BCAAA4", ancla="#C62828",
           eje_x="#C62828", eje_y="#2E7D32", eje_z="#1565C0",
           yaw="#2B3FD6", cadera="#B03AA8", rodilla="#16A9BC", eslabon="#9E9E9E")

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})


def _equal3d(ax, c, r):
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))


def _surface(ax, c, half=1.4):
    X = [c[0] - half, c[0] + half, c[0] + half, c[0] - half]
    Y = [c[1] - half, c[1] - half, c[1] + half, c[1] + half]
    ax.add_collection3d(Poly3DCollection([list(zip(X, Y, [0] * 4))], facecolor=COL["suelo"], alpha=0.45,
                                         edgecolor="#8D6E63"))


def body_vertices(robot, T_WB):
    """Vértices del prisma triangular en el mundo: (3 superiores, 3 inferiores)."""
    Rb, t = robot.body.circumradius, robot.body.thickness / 2
    ang = np.deg2rad([0, 120, 240])
    top = np.array([[Rb * np.cos(a), Rb * np.sin(a), t] for a in ang])
    bot = np.array([[Rb * np.cos(a), Rb * np.sin(a), -t] for a in ang])
    f = lambda V: (T_WB[:3, :3] @ V.T).T + T_WB[:3, 3]
    return f(top), f(bot)


def _body(ax, robot, T_WB):
    top, bot = body_vertices(robot, T_WB)
    faces = [top, bot] + [[top[i], top[(i + 1) % 3], bot[(i + 1) % 3], bot[i]] for i in range(3)]
    ax.add_collection3d(Poly3DCollection(faces, facecolor=COL["cuerpo"], alpha=0.85, edgecolor="k", linewidth=0.6))


def draw_robot(ax, robot, T_WB, q, anchors=None, surface=True, lw=3.0, view=(24, -62), radius=0.95,
               center=(0.0, 0.0, 0.35), joints=True, flat=None):
    """Dibuja cuerpo + 3 patas (orígenes de los marcos DH) + anclajes + superficie."""
    c = np.asarray(center, float)
    if surface:
        _surface(ax, c, half=(flat[0] if flat else 1.4))
    _body(ax, robot, T_WB)
    for i in range(3):
        pts = np.array([T[:3, 3] for T in robot.limb_frames_world(T_WB, i, q[i])])
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-", color=COL["eslabon"], lw=lw, solid_capstyle="round")
        if joints:
            ax.scatter(*pts[0], color=COL["yaw"], s=34, depthshade=False)
            ax.scatter(*pts[1], color=COL["cadera"], s=34, depthshade=False)
            ax.scatter(*pts[2], color=COL["rodilla"], s=34, depthshade=False)
        ax.scatter(*pts[3], color="#757575", s=46, depthshade=False)
        ax.text(*(pts[0] + [0, 0, 0.09]), f"{i + 1}", color=COL["pata"][i], fontsize=10, weight="bold")
    if anchors is not None:
        for a in anchors:
            if a is not None:
                ax.scatter(*a.p, marker="s", s=40, color=COL["ancla"], zorder=5, depthshade=False)
    if flat:      # caja con escala igual en los tres ejes: (semilado xy, z_min, z_max)
        h, z0, z1 = flat
        ax.set_xlim(c[0] - h, c[0] + h); ax.set_ylim(c[1] - h, c[1] + h); ax.set_zlim(z0, z1)
        ax.set_box_aspect((2 * h, 2 * h, z1 - z0))
    else:
        _equal3d(ax, c, radius)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    ax.view_init(*view)


def draw_leg_frames(ax, leg, q, scale=0.12):
    """Marcos DH 0..3 de una pata (en su marco de montaje): ejes x (rojo), y (verde), z (azul)."""
    Ts = leg.frames(q)
    pts = np.array([T[:3, 3] for T in Ts])
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-", color="#455A64", lw=4, alpha=0.85)
    for k, T in enumerate(Ts):
        o = T[:3, 3]
        for col, j in (("eje_x", 0), ("eje_y", 1), ("eje_z", 2)):
            d = T[:3, j] * scale
            ax.plot([o[0], o[0] + d[0]], [o[1], o[1] + d[1]], [o[2], o[2] + d[2]], color=COL[col], lw=1.5)
        off = T[:3, 2] * scale * 1.3 + T[:3, 0] * scale * 0.25
        ax.text(*(o + off), f"{k}", fontsize=10, weight="bold", color="k")
    ax.scatter(*pts.T, color="k", s=12)
    c = pts.mean(axis=0)
    _equal3d(ax, c, 0.62)
    ax.set_xlabel("x$_0$"); ax.set_ylabel("y$_0$"); ax.set_zlabel("z$_0$")
    ax.view_init(24, -58)


def draw_top_view(ax, robot, T_WB, q, anchors, title="", span=1.35, ghost=None):
    """Vista superior (plano de la superficie): cuerpo, patas proyectadas y anclajes activos."""
    top, _ = body_vertices(robot, T_WB)
    ax.fill(top[:, 0], top[:, 1], color=COL["cuerpo"], alpha=0.85)
    for i in range(3):
        pts = np.array([T[:3, 3] for T in robot.limb_frames_world(T_WB, i, q[i])])
        ax.plot(pts[:, 0], pts[:, 1], "-o", color=COL["pata"][i], lw=2.2, ms=2.5)
    if ghost is not None:
        for a in ghost:
            if a is not None:
                ax.scatter(*a.p[:2], marker="s", s=30, facecolor="none", edgecolor="#9E9E9E", zorder=4)
    for a in anchors:
        if a is not None:
            ax.scatter(*a.p[:2], marker="s", s=36, color=COL["ancla"], zorder=5)
    ax.set_aspect("equal")
    ax.set_xlim(-span + 0.25, span + 0.25); ax.set_ylim(-span, span)
    ax.set_title(title, fontsize=9); ax.grid(alpha=0.25); ax.tick_params(labelsize=7)
