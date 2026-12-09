"""Genera las figuras del capítulo en ./figuras (PNG, 200 dpi).

La figura 1 del capítulo es el esquema de partida del RT-3 (fig01_esquema_rt3.png) y se aporta aparte.

Uso (PyCharm o terminal, desde la raíz del proyecto):
    python scripts/generar_figuras.py
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Wedge, Rectangle, FancyArrowPatch, Arc, Circle

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rt3 import RobotRT3, Leg, hom, log_so3
from rt3.gait import crawl_cycle
from rt3.dynamics import FreeFloating
from rt3.plotting import draw_robot, draw_leg_frames, draw_top_view, COL
from rt3.ik_numeric import ik_dls
from rt3.newton_euler import AnchoredDynamics
from rt3.contacts import optimize_grip, cone_margin
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metricas

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figuras")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(7)
R = RobotRT3()
L = R.legs[0]
T0 = R.nominal_body_pose()
A0 = R.nominal_anchors()
q0, ok = R.stance_ik(T0, A0)
assert ok
Rb, b = R.body.circumradius, R.body.side
P = L.p


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("  ->", name)


# ---- Fig. 2: abstracción geométrica y topológica ---------------------------------------------------
fig = plt.figure(figsize=(12.4, 4.4))
# (a) vista superior del cuerpo
ax = fig.add_subplot(1, 3, 1)
ang = np.deg2rad([0, 120, 240])
V = np.array([[Rb * np.cos(a), Rb * np.sin(a)] for a in ang])
ax.fill(V[:, 0], V[:, 1], color="#CFD8DC", ec="#37474F", lw=1.5)
ax.add_patch(Circle((0, 0), Rb, fill=False, ls="--", ec="#90A4AE", lw=1))
for i, a in enumerate(ang):
    v = V[i]
    ax.add_patch(FancyArrowPatch(v, v + 0.28 * np.array([np.cos(a), np.sin(a)]), arrowstyle="-|>", mutation_scale=9, color=COL["eje_x"], lw=1.6))
    ax.add_patch(FancyArrowPatch(v, v + 0.28 * np.array([-np.sin(a), np.cos(a)]), arrowstyle="-|>", mutation_scale=9, color=COL["eje_y"], lw=1.6))
    ax.scatter(*v, s=70, color=COL["yaw"], zorder=5)
    ax.text(*(v * 1.0 + 0.40 * np.array([np.cos(a), np.sin(a)]) + 0.05 * np.array([-np.sin(a), np.cos(a)])),
            f"pata {i + 1}\n$\\psi_{i + 1}$={int(round(np.rad2deg(a)))}°", ha="center", va="center", fontsize=8)
ax.add_patch(FancyArrowPatch((0, 0), (0.34, 0), arrowstyle="-|>", mutation_scale=9, color=COL["eje_x"], lw=1.6))
ax.add_patch(FancyArrowPatch((0, 0), (0, 0.34), arrowstyle="-|>", mutation_scale=9, color=COL["eje_y"], lw=1.6))
ax.text(0.10, -0.10, "x$_B$", color=COL["eje_x"]); ax.text(0.04, 0.33, "y$_B$", color=COL["eje_y"])
ax.annotate("", xy=V[1], xytext=V[2], arrowprops=dict(arrowstyle="<->", color="#37474F"))
ax.text(-0.36, 0.0, "b", fontsize=10, color="#37474F", ha="center")
ax.text(0.55, -0.82, "$R_b=b/\\sqrt{3}$\n(círculo discontinuo)", fontsize=8, color="#546E7A", ha="center")
ax.set_aspect("equal"); ax.set_xlim(-0.95, 1.1); ax.set_ylim(-0.95, 0.95); ax.axis("off")
ax.set_title("(a) Cuerpo: triángulo equilátero, simetría C$_3$", fontsize=10)

# (b) pata en su plano vertical
ax = fig.add_subplot(1, 3, 2)
qn = R.q_nom[0]
Ts = L.frames(qn)
r_of = lambda T: np.hypot(T[0, 3], T[1, 3]) * np.sign(T[0, 3])
pts = np.array([[r_of(T), T[2, 3]] for T in Ts])      # mount, cadera, rodilla, pie
ax.add_patch(Rectangle((-0.62, -0.125), 0.62, 0.25, fc="#CFD8DC", ec="#37474F"))
ax.text(-0.31, 0.0, "cuerpo", ha="center", va="center", fontsize=8)
ax.plot([0, 0], [-0.70, 0.40], color=COL["yaw"], lw=3, alpha=0.8)
ax.text(0.03, 0.34, "$z_0$ = eje de guiñada ($q_1$)", color=COL["yaw"], fontsize=8)
hip, knee, foot = pts[1], pts[2], pts[3]
ax.plot([0, hip[0]], [0, hip[1]], color="#546E7A", lw=1.2)
ax.plot([hip[0], knee[0]], [hip[1], knee[1]], color=COL["eslabon"], lw=6, solid_capstyle="round")
ax.plot([knee[0], foot[0]], [knee[1], foot[1]], color=COL["eslabon"], lw=6, solid_capstyle="round")
ax.scatter(*hip, s=120, color=COL["cadera"], zorder=5); ax.scatter(*knee, s=120, color=COL["rodilla"], zorder=5)
ax.scatter(*foot, s=140, color="#757575", zorder=5)
ax.text(hip[0] + 0.02, hip[1] + 0.10, "cadera ($q_2$)", color=COL["cadera"], fontsize=8, ha="left")
ax.text(knee[0] + 0.05, knee[1] + 0.02, "rodilla ($q_3$)", color=COL["rodilla"], fontsize=8)
ax.text(P.a0 / 2, -0.10, "$a_0$", fontsize=8, ha="center")
ax.text(-0.045, P.d1 / 2, "$d_1$", fontsize=8, ha="right", va="center")
ax.text((hip[0] + knee[0]) / 2 + 0.04, (hip[1] + knee[1]) / 2 - 0.09, "$L_1$ fémur", fontsize=8, ha="center")
ax.text((knee[0] + foot[0]) / 2 - 0.05, (knee[1] + foot[1]) / 2 + 0.05, "$L_2$ tibia", fontsize=8, ha="right")
h = -foot[1]
ax.plot([-0.6, 1.2], [foot[1], foot[1]], color="#8D6E63", lw=2)
ax.fill_between([-0.6, 1.2], foot[1] - 0.05, foot[1], color=COL["suelo"], alpha=0.6)
ax.text(1.17, foot[1] + 0.03, "superficie", fontsize=8, ha="right", color="#6D4C41")
ax.add_patch(Wedge(foot, 0.30, 90 - np.rad2deg(P.cone), 90 + np.rad2deg(P.cone), fc="#FFB74D", alpha=0.45, ec="#EF6C00"))
ax.plot([foot[0], foot[0]], [foot[1], foot[1] + 0.34], ls="--", color="#EF6C00", lw=1)
ax.text(foot[0] + 0.03, foot[1] + 0.38, "$n$", color="#EF6C00", fontsize=9)
ax.text(foot[0] + 0.30, foot[1] + 0.12, "cono de la\ngarra ($\\gamma$)", fontsize=8, color="#E65100", ha="left")
ax.set_aspect("equal"); ax.set_xlim(-0.7, 1.25); ax.set_ylim(foot[1] - 0.12, 0.5); ax.axis("off")
ax.set_title("(b) Pata R–R–R en su plano: guiñada + plano 2R", fontsize=10)

# (c) grafo topológico (patas 1 y 2 ancladas, pata 3 en vuelo)
ax = fig.add_subplot(1, 3, 3)
ax.set_xlim(-0.2, 10.2); ax.set_ylim(-1.9, 8.0); ax.axis("off")
cols = [1.6, 5.0, 8.4]
ax.add_patch(FancyBboxPatch((3.6, 7.1), 2.8, 0.7, boxstyle="round,pad=0.05", fc="#CFD8DC", ec="#37474F")); ax.text(5.0, 7.45, "Cuerpo", ha="center", va="center", weight="bold")
ax.add_patch(FancyBboxPatch((3.6, -0.55), 2.8, 0.7, boxstyle="round,pad=0.05", fc="#D7CCC8", ec="#6D4C41")); ax.text(5.0, -0.2, "Asteroide", ha="center", va="center", weight="bold")
ys = [5.5, 4.0, 2.5]
for i, x in enumerate(cols):
    nodes = [(x, ys[0]), (x, ys[1]), (x, ys[2])]
    prev = (5.0 + (x - 5.0) * 0.45, 7.1)
    jcol = [COL["yaw"], COL["cadera"], COL["rodilla"]]
    jlab = ["R $q_1$", "R $q_2$", "R $q_3$"]
    pts_ = [prev] + nodes
    for k in range(3):
        a_, b_ = pts_[k], pts_[k + 1]
        ax.plot([a_[0], b_[0]], [a_[1], b_[1]], color=jcol[k], lw=2.5)
        ax.text((a_[0] + b_[0]) / 2 + 0.15, (a_[1] + b_[1]) / 2, jlab[k], fontsize=7.5, color=jcol[k], va="center")
    for k, nd in enumerate(nodes):
        ax.scatter(*nd, s=260, color="white", ec="#37474F", zorder=5)
        ax.text(nd[0], nd[1], f"E{k + 1}", ha="center", va="center", fontsize=7.5, zorder=6)
    anchored = i < 2
    tgt = (5.0 + (x - 5.0) * 0.45, 0.15)
    ax.plot([x, tgt[0]], [ys[2], tgt[1]], color="#C62828" if anchored else "#9E9E9E", lw=2.2, ls="-" if anchored else (0, (3, 3)))
    ax.text((x + tgt[0]) / 2 - 0.25, (ys[2] + tgt[1]) / 2 + 0.3, "S" if anchored else "S abierta", fontsize=7.5, color="#C62828" if anchored else "#757575", ha="right" if i < 2 else "left")
    ax.text(x - 0.45, ys[0] + 0.05, f"pata {i + 1}", ha="right", va="center", fontsize=8.5, color=COL["pata"][i], weight="bold")
ax.fill([1.6, 5.0, 8.4 * 0 + 5.0, 1.6], [2.5, 2.5, 0.15, 0.15], color="#FFCDD2", alpha=0.0)
ax.text(5.0, -1.45, "pata 3 en vuelo: k = 2 anclajes\nlazos independientes $\\nu = J-N+1 = 1$", ha="center", fontsize=8.5, color="#B71C1C")
ax.set_title("(c) Grafo cinemático (E$_j$ = eslabón j de la pata)", fontsize=10)
fig.tight_layout()
save(fig, "fig02_abstraccion_geometrica_topologica.png")

# ---- Fig. 3: postura nominal ------------------------------------------------------------------------
fig = plt.figure(figsize=(7.0, 5.0)); ax = fig.add_subplot(111, projection="3d")
draw_robot(ax, R, T0, q0, A0, flat=(1.2, -0.02, 0.85), view=(28, -28))
ax.set_title("RT-3 en postura nominal: tres anclajes sobre la superficie del asteroide")
ax.tick_params(labelsize=6.5); ax.locator_params(nbins=5)
save(fig, "fig03_postura_nominal.png")

# ---- Fig. 4: marcos DH de una pata ------------------------------------------------------------------
qd = np.deg2rad([25, 20, -75])
fig = plt.figure(figsize=(6.2, 5.2)); ax = fig.add_subplot(111, projection="3d")
draw_leg_frames(ax, L, qd, scale=0.13)
ax.tick_params(labelsize=7)
ax.set_title("Marcos Denavit-Hartenberg de una pata 3R (0 = montaje, 3 = pie)")
save(fig, "fig04_marcos_dh.png")

# ---- Fig. 5: las cuatro soluciones de la IK ---------------------------------------------------------
q_t = np.deg2rad([20, 12, -92])
p_t = L.fk(q_t)[:3, 3]
sols = L.ik(p_t, only_valid=False)
assert len(sols) == 4
nombres = ["guiñada adelante, rodilla +", "guiñada adelante, rodilla −", "guiñada atrás, rodilla +", "guiñada atrás, rodilla −"]
fig = plt.figure(figsize=(8.6, 8.2))
for k, s in enumerate(sols):
    ax = fig.add_subplot(2, 2, k + 1, projection="3d")
    pp = np.array([T[:3, 3] for T in L.frames(s)])
    ax.plot(*pp.T, "-", color=COL["eslabon"], lw=4)
    ax.scatter(*pp[0], color="k", s=12); ax.scatter(*pp[1], color=COL["cadera"], s=40, depthshade=False)
    ax.scatter(*pp[2], color=COL["rodilla"], s=40, depthshade=False); ax.scatter(*pp[3], color=COL["ancla"], marker="s", s=44, depthshade=False)
    u = L.approach(s) * 0.25
    ax.plot([pp[3, 0], pp[3, 0] + u[0]], [pp[3, 1], pp[3, 1] + u[1]], [pp[3, 2], pp[3, 2] + u[2]], color="#EF6C00", lw=2)
    c = pp.mean(0); r = 0.62
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(24, -58)
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    lim = "dentro de límites" if L.within_limits(s) else "FUERA de límites"
    ang_c = np.rad2deg(np.arccos(np.clip(L.approach(s) @ np.array([0, 0, -1.0]), -1, 1)))
    cono = "cono OK" if ang_c <= np.rad2deg(P.cone) else "FUERA del cono"
    ax.set_title(nombres[k], fontsize=9.5)
    ax.text2D(0.5, -0.04, f"q = ({', '.join(f'{np.rad2deg(x):.0f}' for x in s)})°  [{lim}]\n"
              f"aproximación a {ang_c:.0f}° de la vertical  [{cono}]", transform=ax.transAxes, fontsize=7.8, va="top", ha="center")
fig.subplots_adjust(hspace=0.5, wspace=0.05)
fig.suptitle("Cuatro posturas de la pata para una misma posición del pie (naranja: eje de aproximación de la garra)", fontsize=10)
save(fig, "fig05_soluciones_ik.png")

# ---- Fig. 6: espacio de trabajo, mapa de anclaje y zona de perforación ------------------------------
N = 40000
pts = np.zeros((N, 3)); wman = np.zeros(N)
for k in range(N):
    qq = L.random_q(rng); pts[k] = L.foot(qq); wman[k] = L.manipulability(qq)
r_s = np.hypot(pts[:, 0], pts[:, 1]) * np.sign(pts[:, 0])
fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.4), constrained_layout=True)
sc = axs[0].scatter(r_s, pts[:, 2], c=wman, s=2, cmap="viridis")
axs[0].set_xlabel("distancia radial al eje de guiñada [m]"); axs[0].set_ylabel("z$_0$ sobre el plano de montaje [m]")
axs[0].set_title("(a) Alcance del pie (plano radial)"); axs[0].set_aspect("equal"); axs[0].grid(alpha=.3)
fig.colorbar(sc, ax=axs[0], label="manipulabilidad $w=|\\det J|$", pad=0.02, fraction=0.04)
rs = np.linspace(-0.2, 1.3, 120); zs = np.linspace(-1.2, 0.3, 100)
W = np.full((len(zs), len(rs)), np.nan)
for a_, z in enumerate(zs):
    for b_, r in enumerate(rs):
        sl = [s for s in L.ik([r, 0.0, z]) if L.in_cone(s, [0, 0, 1])]
        if sl:
            W[a_, b_] = max(L.manipulability(s) for s in sl)
im = axs[1].imshow(W, origin="lower", extent=[rs[0], rs[-1], zs[0], zs[-1]], cmap="magma", aspect="equal")
for hh, lab in ((0.55, "h = 0,55 m (marcha)"), (0.30, "h = 0,30 m (perforación)")):
    axs[1].axhline(-hh, color="w", ls="--", lw=0.9); axs[1].text(1.28, -hh + 0.015, lab, color="w", fontsize=7.5, ha="right")
axs[1].set_xlabel("distancia radial al eje de guiñada [m]"); axs[1].set_ylabel("z$_0$ [m]")
axs[1].set_title("(b) Anclaje posible: garra dentro del cono"); fig.colorbar(im, ax=axs[1], label="$w$", pad=0.02, fraction=0.04)
Hw = 0.30
xs = np.linspace(-0.7, 0.7, 141); zone = []
for x in xs:
    for y in xs:
        _, ok_ = R.stance_ik(R.body_pose_for_tool([x, y, 0.0]), A0)
        if ok_:
            zone.append((x, y))
zone = np.array(zone)
axs[2].scatter(zone[:, 0], zone[:, 1], s=3, color="#26A69A", alpha=0.7)
tri = np.array([a.p[:2] for a in A0] + [A0[0].p[:2]])
axs[2].plot(tri[:, 0], tri[:, 1], "s-", color=COL["ancla"], lw=1.2, ms=6)
axs[2].set_aspect("equal"); axs[2].grid(alpha=.3); axs[2].set_xlim(-1.2, 1.2); axs[2].set_ylim(-1.2, 1.2)
area_zone = len(zone) * (xs[1] - xs[0]) ** 2
axs[2].set_title(f"(c) Puntos de perforación sin reanclar ({area_zone:.2f} m²)")
axs[2].set_xlabel("x [m]"); axs[2].set_ylabel("y [m]")
save(fig, "fig06_espacio_trabajo.png")


# ---- Fig. 7: IK numérica DLS frente a la analítica ----------------------------------------------------
from rt3 import wrap
rng2 = np.random.default_rng(11)
fig, axs = plt.subplots(1, 4, figsize=(15.5, 3.6), constrained_layout=True)
its = []
for k in range(400):
    q = L.random_q(rng2); p = L.foot(q)
    q0_ = np.clip(q + rng2.normal(size=3) * np.deg2rad(25), P.q_min, P.q_max)
    qs_, info = ik_dls(L, p, q0_)
    if info["convergio"]:
        its.append(info["iter"])
        if k < 25:
            axs[0].semilogy(info["historial"], lw=1, alpha=0.8)
axs[0].set_xlabel("iteración"); axs[0].set_ylabel("error de posición [m]"); axs[0].set_title("(a) Convergencia (semilla a 25° de la solución)")
axs[0].axhline(1e-10, color="k", ls=":", lw=0.8); axs[0].grid(alpha=.3); axs[0].set_xlim(0, 40)
axs[1].hist(its, bins=np.arange(0, 45, 2), color="#5C6BC0"); axs[1].set_xlabel("iteraciones hasta converger"); axs[1].set_ylabel("casos (de 400)")
axs[1].set_title(f"(b) Iteraciones (media {np.mean(its):.1f})"); axs[1].grid(alpha=.3)
dl = np.linspace(0, 0.4, 21); errs = []
for d_ in dl:
    pu = np.array([P.a0 + P.L1 + P.L2 + d_, 0.0, P.d1]); errs.append(ik_dls(L, pu, R.q_nom[0], max_iter=400)[1]["error"])
axs[2].plot(dl, errs, "o-", color="#EF6C00", ms=3, label="DLS: error final"); axs[2].plot(dl, dl, "k--", lw=0.9, label="distancia al espacio de trabajo")
axs[2].axvspan(1e-4, 0.4, color="#FFCDD2", alpha=0.35); axs[2].text(0.2, 0.03, "analítica: sin solución", ha="center", fontsize=8, color="#B71C1C")
axs[2].set_xlabel("objetivo más allá del alcance [m]"); axs[2].set_ylabel("error [m]"); axs[2].set_title("(c) Objetivo inalcanzable"); axs[2].legend(fontsize=7, loc="upper left"); axs[2].grid(alpha=.3)
Mx = metricas._dls(R, L)
axs[3].bar(["analítica", "DLS"], [Mx["t_analitica_us"], Mx["t_dls_us"]], color=["#26A69A", "#5C6BC0"]); axs[3].set_yscale("log")
axs[3].set_ylabel("µs por solución (Python/NumPy)"); axs[3].set_title("(d) Coste por solución"); axs[3].grid(alpha=.3, axis="y")
save(fig, "fig07_ik_numerica_dls.png")

# ---- Fig. 8: dinámica y fuerzas de agarre -----------------------------------------------------------
Dn = metricas._dinamica(R, T0, A0, q0)
D = AnchoredDynamics(R); zq = np.zeros((3, 3)); tool = R.tool_point_world(T0)
fig, axs = plt.subplots(1, 3, figsize=(13.6, 3.9), constrained_layout=True)
cs = Dn["agarre"]; xl = [f"({c['F'][0]:.0f}, {c['F'][1]:.0f}, {c['F'][2]:.0f}) N" for c in cs]; xx = np.arange(len(cs))
axs[0].bar(xx - 0.2, [c["m_min"] for c in cs], 0.4, label="mínima norma", color="#90A4AE")
axs[0].bar(xx + 0.2, [c["m_opt"] for c in cs], 0.4, label="óptimo (LP)", color="#26A69A")
axs[0].set_xticks(xx); axs[0].set_xticklabels(xl, fontsize=7.5); axs[0].set_ylabel("menor margen de adherencia [N]")
axs[0].set_title("(a) Reparto de las fuerzas de agarre"); axs[0].legend(fontsize=7.5); axs[0].grid(alpha=.3, axis="y")
th = np.linspace(0, 200, 21); tt = []
for Fz in th:
    F = np.array([0, 0, Fz]); wext = (F, np.cross(tool - T0[:3, 3], F) + [0, 0, 15.0 * Fz / 120])
    G, rhs = D.balance(T0, q0, zq, zq, [0, 1, 2], w_ext=wext); f = np.linalg.pinv(G) @ rhs
    tt.append(D.joint_torques(T0, q0, zq, zq, [0, 1, 2], f)[0])
tt = np.array(tt)
for j, (lab, col) in enumerate((("q$_1$", COL["yaw"]), ("q$_2$", COL["cadera"]), ("q$_3$", COL["rodilla"]))):
    axs[1].plot(th, tt[:, j], color=col, label=lab)
axs[1].set_xlabel("empuje de la perforadora [N]"); axs[1].set_ylabel("par de la pata 1 [N·m]"); axs[1].set_title("(b) Pares en estática (anclado)"); axs[1].legend(fontsize=7.5); axs[1].grid(alpha=.3)
labs = ["avance del cuerpo\n(0,30 m en 6 s)", "vuelo de una pata\n(0,30 m en 3 s)", "perforación\n(120 N)"]
vals = [Dn["tau_avance"], Dn["tau_vuelo"], Dn["tau_perf"]]
axs[2].bar(labs, vals, color=["#90A4AE", "#90A4AE", "#EF6C00"]); axs[2].set_yscale("log"); axs[2].set_ylabel("par articular máximo [N·m]")
for k, v in enumerate(vals):
    axs[2].text(k, v * 1.15, f"{v:.2f}".replace(".", ","), ha="center", fontsize=8)
axs[2].set_title("(c) Inercia frente a fuerzas de agarre"); axs[2].tick_params(axis="x", labelsize=7.5); axs[2].grid(alpha=.3, axis="y")
save(fig, "fig08_dinamica_agarre.png")

# ---- Fig. 9: ciclo de marcha (vista superior) -------------------------------------------------------
STEP = (0.30, 0.0, 0.0)
frames = crawl_cycle(R, T0, A0, step=STEP, n_swing=10)
print("  marcha: cuadros =", len(frames), "| todos alcanzables =", all(f["ok"] for f in frames))
sel = [0]
for i in range(3):
    iv = [k for k, f in enumerate(frames) if f["fase"] == f"vuelo pata {i}"]
    ia = [k for k, f in enumerate(frames) if f["fase"] == f"anclaje pata {i}"]
    sel += [iv[len(iv) // 2], ia[0]]
sel.append(len(frames) - 1)
fig, axs = plt.subplots(2, 4, figsize=(12.4, 6.4))
for ax, k in zip(axs.ravel(), sel):
    f = frames[k]
    t_ = f["fase"]
    if t_.startswith("vuelo pata") or t_.startswith("anclaje pata"):      # numeración 1-3 en el texto
        t_ = t_[:-1] + str(int(t_[-1]) + 1)
    draw_top_view(ax, R, f["T_WB"], f["q"], f["anchors"], title=t_, ghost=A0)
fig.suptitle("Ciclo de marcha por anclajes (paso de 0,30 m, vista superior): una pata en vuelo a la vez", fontsize=10)
save(fig, "fig09_ciclo_marcha.png")

# ---- Fig. 10: base libre y giro con dos anclajes -----------------------------------------------------
ff = FreeFloating(R)
Tf = hom(None, [0, 0, 0.55])
Nn, dt = 1000, 0.01
t = np.arange(Nn) * dt
qt = np.repeat(q0[None], Nn, axis=0)
qt[:, 0, 0] += 0.5 * np.sin(2 * np.pi * t / 5)
qt[:, 0, 1] += 0.4 * np.sin(2 * np.pi * t / 5)
qt[:, 0, 2] += 0.35 * np.sin(2 * np.pi * t / 2.5)
poses, coms = ff.simulate(Tf, qt, dt)
pb = (np.array([p[:3, 3] for p in poses]) - Tf[:3, 3])
rv = np.array([log_so3(p[:3, :3]) for p in poses])
fig, axs = plt.subplots(1, 4, figsize=(15.5, 3.5), constrained_layout=True)
axs[0].plot(t, np.rad2deg(qt[:, 0] - q0[0])); axs[0].set_title("Movimiento de la pata 1"); axs[0].set_ylabel("grados"); axs[0].legend(["q1", "q2", "q3"], fontsize=7)
axs[1].plot(t, pb * 1000); axs[1].set_title("Traslación de la base (reacción)"); axs[1].set_ylabel("mm"); axs[1].legend(["x", "y", "z"], fontsize=7)
axs[2].plot(t, np.rad2deg(rv)); axs[2].set_title("Rotación de la base (vector de rotación)"); axs[2].set_ylabel("grados"); axs[2].legend(["x", "y", "z"], fontsize=7)
a_, b_ = A0[1].p, A0[2].p
for Ttot, ls in ((3.0, "-"), (6.0, "--")):
    Ns = int(Ttot / 0.02); s = np.linspace(0, 1, Ns); sm = 3 * s ** 2 - 2 * s ** 3
    p0 = A0[0].p; p1 = p0 + np.array(STEP)
    path = np.array([p0 + (p1 - p0) * v + 0.12 * np.sin(np.pi * u_) * np.array([0, 0, 1]) for v, u_ in zip(sm, s)])
    qs = np.repeat(q0[None], Ns, axis=0)
    for k, p in enumerate(path):
        sol = R.leg_ik_world(T0, 0, p); qs[k, 0] = min(sol, key=lambda x: np.linalg.norm(x - q0[0]))
    th = ff.swing_axis_response(T0, qs, Ttot / (Ns - 1), a_, b_)
    axs[3].plot(np.linspace(0, Ttot, Ns), np.rad2deg(th), ls, label=f"vuelo de {Ttot:.0f} s")
axs[3].set_title("Giro del cuerpo con las patas 2 y 3 ancladas"); axs[3].set_ylabel("grados"); axs[3].legend(fontsize=7)
for ax in axs:
    ax.set_xlabel("t [s]"); ax.grid(alpha=.3)
save(fig, "fig10_base_libre.png")
print("  deriva del CdM del sistema = %.3f mm (debe ser ~0)" % (1000 * np.abs(coms - coms[0]).max()))

# ---- Fig. 11: arquitectura del código ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.8, 5.2)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6.2)
USES = {'transforms.py': '—', 'leg.py': 'transforms', 'contacts.py': 'transforms', 'ik_numeric.py': 'leg', 'robot.py': 'leg, contacts, transforms', 'topology.py': 'robot, transforms', 'newton_euler.py': 'leg, robot, contacts', 'gait.py': 'robot, contacts', 'dynamics.py': 'robot, transforms', 'plotting.py': 'robot, leg'}
pos = {"transforms.py": (0.2, 5.0, "rotaciones, SE(3),\nDH, exp/log, Kabsch"), "leg.py": (3.6, 5.0, "FK, Jacobiano 3x3, IK analítica,\ncono, inercias de eslabón"),
       "contacts.py": (7.0, 5.0, "anclajes, matriz de agarre,\nreparto óptimo (LP)"),
       "ik_numeric.py": (0.2, 3.5, "IK numérica DLS\ncon amortiguación adaptativa"), "robot.py": (3.6, 3.5, "cuerpo + 3 patas,\ncadena cerrada, herramienta"),
       "topology.py": (7.0, 3.5, "grafo, Grübler,\nmovilidad numérica"),
       "newton_euler.py": (0.2, 2.0, "Newton-Euler de patas y cuerpo,\necuación de agarre"), "gait.py": (3.6, 2.0, "marcha por anclajes,\ntrayectorias de vuelo"),
       "dynamics.py": (7.0, 2.0, "base libre, J* generalizado,\ngiro con dos anclajes"), "plotting.py": (3.6, 0.5, "figuras del libro")}
for name, (x, y, txt) in pos.items():
    ax.add_patch(FancyBboxPatch((x, y), 2.8, 1.15, boxstyle="round,pad=0.05", fc="#ECEFF1", ec="#37474F"))
    ax.text(x + 1.4, y + 0.82, name, ha="center", weight="bold", fontsize=9)
    ax.text(x + 1.4, y + 0.42, txt, ha="center", fontsize=7.3)
    ax.text(x + 1.4, y + 0.08, "usa: " + USES[name], ha="center", fontsize=7, color="#546E7A", style="italic")
ax.set_title("Arquitectura del paquete rt3 (cada módulo indica de cuáles depende)", fontsize=10)
save(fig, "fig11_arquitectura_codigo.png")
print("Listo.")
