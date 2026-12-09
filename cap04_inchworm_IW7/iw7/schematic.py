"""Esquema cinemático simplificado del IW-7 (fondo oscuro, articulaciones como cilindros de color, etiquetas con guía).

Cada articulación se dibuja como un cilindro coaxial con su eje de giro (z_{i-1} de la tabla DH) y una flecha curva
que indica el sentido positivo. Código de color: AZUL = giros alrededor del eje del eslabón (balanceo q1, q3, q5, q7),
MORADO = cabeceo del hombro y la muñeca (q2, q6), CIAN = codo (q4). Los tres ejes del hombro y los tres de la muñeca
son concurrentes; aquí se dibujan desplazados a lo largo de su eje solo para que los cilindros no se solapen.
"""
from __future__ import annotations
import numpy as np
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

BG, FLOOR, TXT = "#2B2B2B", "#5A5A5A", "#F2F2F2"
C_ROLL, C_PITCH, C_ELBOW = "#2D3FE0", "#B040C8", "#15C9C9"
T_ROLL, T_PITCH = "#8E9BFF", "#D27BE6"        # versiones claras para el texto sobre fondo oscuro
C_LINK, C_PLATE_A, C_PLATE_B, C_STRUCT = "#BDBDBD", "#E0463C", "#35B04A", "#8A8F94"
JOINT_COLOR = [C_ROLL, C_PITCH, C_ROLL, C_ELBOW, C_ROLL, C_PITCH, C_ROLL]


def _basis(axis):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(a, t); u /= np.linalg.norm(u)
    return a, u, np.cross(a, u)


def cylinder(ax, c, axis, r, h, color, alpha=1.0, n=28):
    a, u, v = _basis(axis)
    th = np.linspace(0, 2 * np.pi, n + 1)
    ring = lambda s: [c + s * h / 2 * a + r * (np.cos(t) * u + np.sin(t) * v) for t in th]
    top, bot = ring(+1), ring(-1)
    faces = [[bot[i], bot[i + 1], top[i + 1], top[i]] for i in range(n)] + [top, bot]
    ax.add_collection3d(Poly3DCollection(faces, facecolors=color, edgecolors=color, linewidths=0.2, alpha=alpha, shade=True))


def sphere(ax, c, r, color, n=14):
    u, v = np.mgrid[0:2 * np.pi:n * 1j, 0:np.pi:n * 1j]
    ax.plot_surface(c[0] + r * np.cos(u) * np.sin(v), c[1] + r * np.sin(u) * np.sin(v), c[2] + r * np.cos(v),
                    color=color, linewidth=0, antialiased=True, shade=True)


def plate(ax, T, size, color, thick=0.03):
    o, R = T[:3, 3], T[:3, :3]
    x, y, z = R[:, 0], R[:, 1], R[:, 2]
    h = size / 2
    pts = lambda s: [o + s * z + sx * h * x + sy * h * y for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    a, b = pts(0), pts(thick)
    faces = [a, b] + [[a[i], a[(i + 1) % 4], b[(i + 1) % 4], b[i]] for i in range(4)]
    ax.add_collection3d(Poly3DCollection(faces, facecolors=color, edgecolors="#222", linewidths=0.4, alpha=1.0))


def curved_arrow(ax, c, axis, r, color, span=1.5 * np.pi, start=0.4, lw=1.6):
    a, u, v = _basis(axis)
    th = np.linspace(start, start + span, 40)
    P = np.array([c + r * (np.cos(t) * u + np.sin(t) * v) for t in th])
    ax.plot(*P.T, color=color, lw=lw)
    d = P[-1] - P[-3]; d /= np.linalg.norm(d)
    n = np.cross(a, d)
    tip = P[-1]
    ax.plot(*np.array([tip - 0.05 * d + 0.025 * n, tip, tip - 0.05 * d - 0.025 * n]).T, color=color, lw=lw)


def label(ax, text, p3, pos, color=TXT, size=9):
    """Etiqueta en `pos` (fracción de ejes: x, y) con línea guía hacia el punto 3D `p3`. x<0.5: columna izquierda."""
    x2, y2, _ = proj3d.proj_transform(p3[0], p3[1], p3[2], ax.get_proj())
    ax.annotate(text, xy=(x2, y2), xycoords="data", xytext=pos, textcoords="axes fraction", color=color, fontsize=size,
                ha="left" if pos[0] < 0.5 else "right", va="center", annotation_clip=False,
                arrowprops=dict(arrowstyle="-", color=color, lw=0.7, shrinkA=2, shrinkB=1, alpha=0.8))


def draw_schematic(ax, arm, T_W0, q, lat, view=(20, -58)):
    """Dibuja estructura de cubos, brazo, articulaciones, placas y etiquetas en español."""
    ax.set_facecolor(BG)
    ax.xaxis.set_pane_color((0, 0, 0, 0)); ax.yaxis.set_pane_color((0, 0, 0, 0)); ax.zaxis.set_pane_color((0, 0, 0, 0))
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.line.set_color(FLOOR); a._axinfo["grid"].update(color=FLOOR, linewidth=0.4)
    ax.set_axis_off()
    # estructura de cubos
    from .plotting import draw_cell
    for c in lat.cells:
        draw_cell(ax, c, lat.pitch, C_STRUCT, 0.35, "#222222", 0.5)
    Ts = [T_W0 @ T for T in arm.frames(q)]
    o = [T[:3, 3] for T in Ts]
    z = [T[:3, 2] for T in Ts]
    p = arm.p
    # eslabones (tubos) y placas
    for i0, i1, rr in ((0, 1, 0.025), (2, 3, 0.04), (4, 5, 0.04), (6, 7, 0.025)):
        d = o[i1] - o[i0]
        cylinder(ax, (o[i0] + o[i1]) / 2, d, rr, np.linalg.norm(d), C_LINK)
    plate(ax, Ts[0] @ np.diag([1, -1, -1, 1]), 0.34, C_PLATE_A, thick=-0.03)         # placa anclada (cara hacia la estructura)
    plate(ax, Ts[7], 0.34, C_PLATE_B)
    # articulaciones: (índice de articulación, posición del centro, longitud, radio)
    d = [0.10, 0.0, 0.14, 0.0, 0.14, 0.0, 0.10]
    for i in range(7):
        ax_i, c = z[i], o[i] + d[i] * z[i]
        h, r = (0.16, 0.075) if i != 3 else (0.20, 0.08)
        if i in (1, 5):
            h, r = 0.14, 0.07
        cylinder(ax, c, ax_i, r, h, JOINT_COLOR[i])
        curved_arrow(ax, c + 0.5 * h * ax_i, ax_i, r + 0.035, JOINT_COLOR[i])
    for k in (2, 3, 5, 6):                                              # nudos esféricos
        pass
    sphere(ax, o[7], 0.0, C_PLATE_B)
    # triedro del mundo
    base = np.array([lat.pitch * (max(c[0] for c in lat.cells) + 1) + 0.25, lat.pitch * (min(c[1] for c in lat.cells)) - 0.15, 0.1])
    for v, col, nm in ((np.array([1, 0, 0]), "#E53935", "X"), (np.array([0, 1, 0]), "#43A047", "Y"), (np.array([0, 0, 1]), "#1E88E5", "Z")):
        ax.plot(*np.array([base, base + 0.3 * v]).T, color=col, lw=2.2)
        ax.text(*(base + 0.36 * v), nm, color=col, fontsize=9, weight="bold", ha="center", va="center")
    ax.view_init(*view)
    return Ts, o, z


def schematic_figure(path, arm, lat, base_port, tool_port, rise=0.55, view=(18, -62), dpi=200):
    """Figura completa: brazo con el extremo libre elevado sobre el nodo `tool_port`, con etiquetas."""
    import matplotlib.pyplot as plt
    from .transforms import inv_hom
    from .plotting import fit3d
    from .robot import IW7
    robot = IW7(arm, lat)
    T_W0 = lat.base_pose(base_port)
    Tw = lat.port_pose(tool_port, 0).copy(); Tw[2, 3] += rise
    sols = arm.ik_sweep(inv_hom(T_W0) @ Tw, 72)
    ok = [s for s in sols if lat.clearance(robot.link_points(T_W0, s[1])) > 0.08]
    q = max(ok, key=lambda s: arm.limit_margin(s[1]))[1]
    fig = plt.figure(figsize=(10.5, 6.2), facecolor=BG)
    ax = fig.add_axes([0.2, 0.02, 0.6, 0.96], projection="3d")
    Ts, o, z = draw_schematic(ax, arm, T_W0, q, lat, view)
    C = np.array(sorted(lat.cells)); lo = C.min(0) * lat.pitch; hi = (C.max(0) + 1) * lat.pitch
    fit3d(ax, np.vstack([np.array(o), [lo, hi]]), 0.12)
    ax.set_box_aspect(None); ax.set_box_aspect((1.4, 1.0, 0.9)) if False else None
    fig.canvas.draw()
    d = [0.10, 0.0, 0.14, 0.0, 0.14, 0.0, 0.10]
    J = [o[i] + d[i] * z[i] for i in range(7)]
    mid = lambda a, b: 0.5 * (o[a] + o[b])
    ctr = np.array([hi[0], 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])])
    L = [("Eslabón 1 (Brazo, L₁)", mid(2, 3), (-0.30, 0.80), TXT), ("Hombro (Guiñada, q₃)", J[2], (-0.30, 0.67), T_ROLL),
         ("Hombro (Cabeceo, q₂)", J[1], (-0.30, 0.55), T_PITCH), ("Hombro (Balanceo, q₁)", J[0], (-0.30, 0.43), T_ROLL),
         ("Placa A (ancla, marco 0)", o[0], (-0.30, 0.31), "#FF7A70"), ("Estructura de cubos", ctr, (-0.30, 0.14), "#C9CED3"),
         ("Codo (Cabeceo, q₄)", J[3], (1.30, 0.88), C_ELBOW), ("Eslabón 2 (Antebrazo, L₂)", mid(4, 5), (1.30, 0.76), TXT),
         ("Muñeca (Balanceo, q₅)", J[4], (1.30, 0.64), T_ROLL), ("Muñeca (Cabeceo, q₆)", J[5], (1.30, 0.52), T_PITCH),
         ("Muñeca (Balanceo placa, q₇)", J[6], (1.30, 0.40), T_ROLL), ("Placa B (libre, marco 7)", o[7], (1.30, 0.28), "#6FE08A")]
    for t, p, pos, col in L:
        label(ax, t, p, pos, col)
    fig.savefig(path, dpi=dpi, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return q
