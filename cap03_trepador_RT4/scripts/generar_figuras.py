"""Genera todas las figuras del capítulo en ./figuras (PNG, 200 dpi).

Uso (PyCharm o terminal, desde la raíz del proyecto):
    python scripts/generar_figuras.py
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rt4 import RobotRT4, Limb, hom, log_so3
from rt4.gait import crawl_cycle
from rt4.dynamics import FreeFloating
import json, time
from rt4 import ik_dls, velocidad_articular, LimbDynamics, distribute_forces, ContactLimits
from rt4.gait import swing_path
from rt4.plotting import draw_robot, draw_limb_frames, draw_wall_view, COL

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figuras")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(7)
R = RobotRT4()
T0 = R.nominal_body_pose()
A0 = R.nominal_anchors()
q0, ok = R.stance_ik(T0, A0)
assert ok


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("  ->", name)


# ---- Fig. 1: robot en postura nominal sobre la pared
fig = plt.figure(figsize=(6.2, 5.2)); ax = fig.add_subplot(111, projection="3d")
draw_robot(ax, R, T0, q0, A0)
ax.set_title("RT-4 en postura nominal: cuatro anclajes sobre la pared")
ax.tick_params(labelsize=6.5); ax.locator_params(nbins=5)
save(fig, "fig01_rt4_postura_nominal.png")

# ---- Fig. 2: marcos DH de una extremidad
qd = np.deg2rad([25, -20, 100, 30, 70, 20])
fig = plt.figure(figsize=(6.2, 5.2)); ax = fig.add_subplot(111, projection="3d")
draw_limb_frames(ax, Limb(), qd, scale=0.11)
ax.tick_params(labelsize=7)
ax.set_title("Marcos Denavit-Hartenberg de una extremidad 6R (0 = montaje, 6 = herramienta)")
save(fig, "fig02_marcos_dh.png")

# ---- Fig. 3: posturas de la cinemática inversa (hombro x codo; la muñeca tiene 2 soluciones por postura)
L = Limb()
q_t = np.deg2rad([20, 10, 70, 40, 60, -30])
T_t = L.fk(q_t)
sols = L.ik(T_t, only_valid=False)          # orden: hombro(+,-) x codo(+,-) x muñeca(+,-)
assert len(sols) == 8
fig = plt.figure(figsize=(8.6, 8.2))
nombres = ["hombro adelante, codo +", "hombro adelante, codo −", "hombro atrás, codo +", "hombro atrás, codo −"]
for k in range(4):
    sa, sb = sols[2 * k], sols[2 * k + 1]
    ax = fig.add_subplot(2, 2, k + 1, projection="3d")
    Ts = L.frames(sa); pts = np.array([T[:3, 3] for T in Ts])
    ax.plot(*pts.T, "-o", color="#1565C0", lw=3, ms=4)
    o = T_t[:3, 3]
    for col, j in (("eje_x", 0), ("eje_y", 1), ("eje_z", 2)):
        d = T_t[:3, j] * 0.12
        ax.plot([o[0], o[0] + d[0]], [o[1], o[1] + d[1]], [o[2], o[2] + d[2]], color=COL[col], lw=2)
    c = pts.mean(0); r = 0.5
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(24, -58)
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ok_ = lambda v: bool(np.all(v >= L.p.q_min) and np.all(v <= L.p.q_max))
    mark = lambda v: "dentro de límites" if ok_(v) else "FUERA de límites"
    fmt = lambda v: "(" + ", ".join(f"{np.rad2deg(x):.0f}" for x in v) + ")°"
    ax.set_title(nombres[k], fontsize=9.5)
    ax.text2D(0.5, -0.04, f"q1..q3 = {fmt(sa[:3])}\nmuñeca A: q4..q6 = {fmt(sa[3:])}  [{mark(sa)}]\n"
              f"muñeca B: q4..q6 = {fmt(sb[3:])}  [{mark(sb)}]", transform=ax.transAxes, fontsize=7.5, va="top", ha="center")
fig.subplots_adjust(hspace=0.45, wspace=0.05)
fig.suptitle("Cuatro posturas del brazo para una misma pose de herramienta\n(cada una admite dos soluciones de muñeca con la misma silueta: 8 en total)", fontsize=10)
save(fig, "fig03_ocho_soluciones_ik.png")

# ---- Fig. 4: espacio de trabajo de la herramienta (posición) en el marco de la pata
N = 40000
pts = np.zeros((N, 3)); wman = np.zeros(N)
for k in range(N):
    q = L.random_q(rng); pts[k] = L.fk(q)[:3, 3]; wman[k] = L.manipulability(q)
r = np.hypot(pts[:, 0], pts[:, 1]) * np.sign(pts[:, 0])
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
sc = axs[0].scatter(r, pts[:, 2], c=wman, s=2, cmap="viridis")
axs[0].set_xlabel("distancia radial al montaje [m]"); axs[0].set_ylabel("z$_0$ (hacia la pared) [m]")
axs[0].set_title("Alcance de la herramienta (plano radial)"); axs[0].set_aspect("equal"); axs[0].grid(alpha=.3)
fig.colorbar(sc, ax=axs[0], label="manipulabilidad $w$", pad=0.03, fraction=0.04)
axs[1].scatter(pts[:, 0], pts[:, 1], s=1, color="#1565C0", alpha=0.25)
axs[1].set_xlabel("x$_0$ [m]"); axs[1].set_ylabel("y$_0$ [m]"); axs[1].set_aspect("equal"); axs[1].grid(alpha=.3)
axs[1].set_title("Alcance visto desde la normal del cuerpo")
save(fig, "fig04_espacio_trabajo.png")

# ---- Fig. 5: mapa de manipulabilidad con la placa paralela a la pared
xs = np.linspace(0.05, 0.95, 90); zs = np.linspace(-0.1, 0.6, 70)
W = np.full((len(zs), len(xs)), np.nan)
q_ref = np.deg2rad([0, -14, 106, 0, 88, 0])
for a, z in enumerate(zs):
    for b, x in enumerate(xs):
        sols_ = L.ik(hom(np.eye(3), [x, 0.0, z]))
        if sols_:
            qs = min(sols_, key=lambda s: np.linalg.norm(s[:3] - q_ref[:3]))
            W[a, b] = L.manipulability(qs)
fig, ax = plt.subplots(figsize=(6.4, 4.0))
im = ax.imshow(W, origin="lower", extent=[xs[0], xs[-1], zs[0], zs[-1]], cmap="magma", aspect="equal")
ax.set_xlabel("distancia radial [m]"); ax.set_ylabel("z$_0$ hacia la pared [m]")
ax.set_title("Manipulabilidad con la placa de agarre paralela a la pared")
fig.colorbar(im, ax=ax, label="$w=\\sqrt{\\det(JJ^T)}$")
save(fig, "fig05_mapa_manipulabilidad.png")

# ---- Fig. 6: ciclo de marcha (vista frontal de la pared)
STEP = (0.0, 0.15, 0.0)
frames = crawl_cycle(R, T0, A0, step=STEP, n_swing=10)
print("  marcha: cuadros =", len(frames), "| todos alcanzables y continuos =", all(f["ok"] for f in frames), "| salto máx = %.3f rad" % max(f["salto"] for f in frames))
sel = [0]
for i in range(4):
    idx_v = [k for k, f in enumerate(frames) if f["fase"] == f"vuelo pata {i}"]
    idx_a = [k for k, f in enumerate(frames) if f["fase"] == f"apoyo pata {i}"]
    sel += [idx_v[len(idx_v) // 2], idx_a[0]]
sel.append(len(frames) - 1)
fig, axs = plt.subplots(2, 5, figsize=(11, 5.6))
for ax, k in zip(axs.ravel(), sel):
    f = frames[k]
    draw_wall_view(ax, R, f["T_WB"], f["q"], f["anchors"], title=f["fase"])
for ax in axs.ravel()[len(sel):]:
    ax.axis("off")
fig.suptitle("Ciclo de marcha trepadora (paso de 0,15 m): una extremidad en vuelo a la vez", fontsize=10)
save(fig, "fig06_ciclo_marcha.png")

# ---- Fig. 7: base libre — reacción del cuerpo al mover la pata 1 sin anclajes
ff = FreeFloating(R)
Tf = hom(None, [0, 0, 0])
Nn, dt = 500, 0.02
t = np.arange(Nn) * dt
qt = np.repeat(q0[None], Nn, axis=0)
qt[:, 0, 0] += 0.6 * np.sin(2 * np.pi * t / 5)
qt[:, 0, 1] += 0.5 * np.sin(2 * np.pi * t / 5)
qt[:, 0, 2] += 0.4 * np.sin(2 * np.pi * t / 2.5)
poses, coms = ff.simulate(Tf, qt, dt)
pb = np.array([p[:3, 3] for p in poses])
rv = np.array([log_so3(p[:3, :3]) for p in poses])
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
axs[0].plot(t, np.rad2deg(qt[:, 0, :3] - q0[0, :3]))
axs[0].set_title("Movimiento de la pata 1 (q$_1$,q$_2$,q$_3$)"); axs[0].set_ylabel("grados"); axs[0].legend(["q1", "q2", "q3"], fontsize=7)
axs[1].plot(t, pb * 1000); axs[1].set_title("Traslación de la base (reacción)"); axs[1].set_ylabel("mm"); axs[1].legend(["x", "y", "z"], fontsize=7)
axs[2].plot(t, np.rad2deg(rv)); axs[2].set_title("Rotación de la base (vector de rotación)"); axs[2].set_ylabel("grados"); axs[2].legend(["x", "y", "z"], fontsize=7)
for ax in axs: ax.set_xlabel("t [s]"); ax.grid(alpha=.3)
save(fig, "fig07_base_libre.png")
print("  deriva del CdM del sistema = %.3f mm (debe ser ~0)" % (1000 * np.abs(coms - coms[0]).max()))

# ---- Fig. 8: arquitectura del código (la flecha A -> B significa «A usa a B»)
fig, ax = plt.subplots(figsize=(10.2, 4.6)); ax.axis("off"); ax.set_xlim(0, 12.2); ax.set_ylim(0, 5.6)
bw, bh = 2.1, 1.0
cajas = {  # nombre: (x, y, texto)
    "scripts/": (0.1, 2.3, "ejemplos y\ngenerar_figuras.py"),
    "gait.py": (2.95, 4.2, "marcha por apoyos"), "dynamics.py": (2.95, 2.9, "base libre,\nJacobiano generalizado"),
    "grasp.py": (2.95, 1.6, "equilibrio y reparto\nde fuerzas de agarre"), "plotting.py": (2.95, 0.3, "figuras del libro"),
    "robot.py": (5.8, 3.55, "cuerpo + 4 patas,\ncadena cerrada"), "ik_numeric.py": (5.8, 2.1, "IK numérica (DLS)"),
    "limb_dynamics.py": (5.8, 0.65, "Newton-Euler\ncon inercias"),
    "limb.py": (8.65, 2.1, "FK, Jacobiano,\nIK analítica 6R"), "transforms.py": (8.65, 0.55, "SE(3), DH, exp/log"),
}
for nom, (x, y, txt) in cajas.items():
    ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0.04", fc="#ECEFF1", ec="#37474F"))
    ax.text(x + bw / 2, y + 0.72, nom, ha="center", weight="bold", fontsize=8.5)
    ax.text(x + bw / 2, y + 0.28, txt, ha="center", fontsize=7)
def flecha(a, b, rad=0.0):
    xa, ya, _ = cajas[a]; xb, yb, _ = cajas[b]
    if abs(xb - xa) < 1e-6:                      # misma columna: flecha vertical
        p0, p1 = (xa + bw / 2, ya - 0.04), (xb + bw / 2, yb + bh + 0.04)
    elif xb > xa: p0, p1 = (xa + bw + 0.04, ya + bh / 2), (xb - 0.04, yb + bh / 2)
    else: p0, p1 = (xa - 0.04, ya + bh / 2), (xb + bw + 0.04, yb + bh / 2)
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="->", color="#455A64", connectionstyle=f"arc3,rad={rad}"))
for u in ("gait.py", "dynamics.py", "grasp.py", "plotting.py"): flecha("scripts/", u)
for u in ("gait.py", "dynamics.py", "grasp.py", "plotting.py"): flecha(u, "robot.py")
flecha("grasp.py", "limb_dynamics.py"); flecha("scripts/", "ik_numeric.py", rad=0.0)
for u in ("robot.py", "ik_numeric.py", "limb_dynamics.py"): flecha(u, "limb.py")
flecha("limb.py", "transforms.py")
ax.set_title("Arquitectura del paquete rt4 (una flecha A → B significa «A usa a B»)", fontsize=10)
save(fig, "fig08_arquitectura_codigo.png")

# =====================================================================================
# Ampliación: IK numérica (DLS), dinámica Newton-Euler y reparto de fuerzas de agarre
# =====================================================================================
res_num = {}

# ---- Fig. 9: IK numérica vs analítica
rng2 = np.random.default_rng(21)
Np = 400
casos = []
for _ in range(Np):
    qt = L.random_q(rng2)
    casos.append((qt, L.fk(qt), np.clip(qt + rng2.normal(0, 0.3, 6), L.p.q_min, L.p.q_max), L.random_q(rng2)))
modos = [("ninguno", "pseudoinversa (λ≈0)", {}), ("fijo", "DLS fijo (λ=0,05)", {"lam": 0.05}), ("adaptativo", "DLS adaptativo", {})]
stat = {}
for modo, nombre, kw in modos:
    for semilla, idx in (("cercana", 2), ("aleatoria", 3)):
        okc, its, t0 = 0, [], time.perf_counter()
        for c_ in casos:
            r_ = ik_dls(L, c_[1], c_[idx], modo=modo, **kw)
            okc += r_.converged; its.append(r_.iterations)
        dt_ = (time.perf_counter() - t0) / Np * 1000
        stat[(modo, semilla)] = (100 * okc / Np, float(np.mean(its)), dt_)
t0 = time.perf_counter()
for c_ in casos:
    L.ik(c_[1])
t_ana = (time.perf_counter() - t0) / Np * 1000
res_num["ik"] = {f"{m}|{s_}": dict(exito_pct=v[0], iter_media=v[1], ms=v[2]) for (m, s_), v in stat.items()}
res_num["ik"]["analitica_ms"] = t_ana
print("  IK:", {k: tuple(round(x, 2) for x in v) for k, v in stat.items()}, "| analítica ms:", round(t_ana, 3))
qt, Td, q0n, _ = casos[3]
fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6), constrained_layout=True)
for (modo, nombre, kw), col in zip(modos, ["#C62828", "#EF6C00", "#1565C0"]):
    r_ = ik_dls(L, Td, q0n, modo=modo, max_iter=60, **kw)
    axs[0].semilogy(r_.history, color=col, lw=2, label=nombre)
axs[0].set_xlabel("iteración"); axs[0].set_ylabel("error de pose ‖e‖"); axs[0].set_title("Convergencia (semilla cercana)")
axs[0].legend(fontsize=7); axs[0].grid(alpha=.3, which="both")
xx = np.arange(3); wd = 0.38
for k_, (semilla, col) in enumerate((("cercana", "#1565C0"), ("aleatoria", "#90A4AE"))):
    axs[1].bar(xx + (k_ - .5) * wd, [stat[(m, semilla)][0] for m, _, _ in modos], wd, color=col, label=f"semilla {semilla}")
axs[1].set_xticks(xx); axs[1].set_xticklabels(["pseudoinv.", "DLS fijo", "DLS adapt."], fontsize=8)
axs[1].set_ylabel("convergencia [%]"); axs[1].set_title("Tasa de éxito (400 poses, ≤200 iter.)"); axs[1].legend(fontsize=7, loc="upper right", ncol=2); axs[1].set_ylim(0, 125)
etq = ["analítica", "DLS adapt.\n(cercana)"]
vals = [t_ana, stat[("adaptativo", "cercana")][2]]
axs[2].bar(etq, vals, color=["#2E7D32", "#1565C0"]); axs[2].set_ylabel("ms por solución"); axs[2].set_title("Tiempo de cómputo (Python/NumPy)")
for i_, v_ in enumerate(vals): axs[2].text(i_, v_, f"{v_:.2f}", ha="center", va="bottom", fontsize=8)
save(fig, "fig09_ik_numerica.png")

# ---- Fig. 10: singularidad de muñeca, pseudoinversa vs DLS
q5s = np.deg2rad(np.logspace(np.log10(60), np.log10(0.05), 90))
xd = np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.3])
curvas = {"pseudoinversa": 0.0, "DLS λ=0,02": 0.02, "DLS λ=0,10": 0.10}
nq = {k: [] for k in curvas}; er = {k: [] for k in curvas}
for q5 in q5s:
    qq = np.array([0.0, np.deg2rad(-14), np.deg2rad(106), 0.0, q5, 0.0]); J = L.jacobian(qq)
    for k, lam in curvas.items():
        qd_ = velocidad_articular(J, xd, lam); nq[k].append(np.linalg.norm(qd_)); er[k].append(np.linalg.norm(xd - J @ qd_))
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6), constrained_layout=True)
for (k, _), col in zip(curvas.items(), ["#C62828", "#EF6C00", "#1565C0"]):
    axs[0].loglog(np.rad2deg(q5s), nq[k], color=col, lw=2, label=k)
    axs[1].loglog(np.rad2deg(q5s), np.maximum(er[k], 1e-12), color=col, lw=2, label=k)
for ax in axs: ax.set_xlabel("q₅ [°] (→ 0: singularidad de muñeca)"); ax.invert_xaxis(); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
axs[0].set_ylabel("‖q̇‖ [rad/s]"); axs[0].set_title("Velocidad articular exigida")
axs[1].set_ylabel("‖ẋ − J q̇‖"); axs[1].set_title("Error de seguimiento de la velocidad")
save(fig, "fig10_singularidad_dls.png")
res_num["singularidad"] = {k: dict(qdot_en_0p05deg=float(nq[k][-1]), err_en_0p05deg=float(er[k][-1])) for k in curvas}

# ---- Fig. 11: pares de la pata 1 durante un vuelo (gravedad de laboratorio vs microgravedad)
Dn = LimbDynamics(L)
Tv, Nt = 2.0, 160
tt = np.linspace(0, Tv, Nt); tau_s = tt / Tv
esc = 10 * tau_s ** 3 - 15 * tau_s ** 4 + 6 * tau_s ** 5                       # escala de tiempo quíntica
p0 = A0[0][:3, 3].copy(); p1 = p0 + np.array(STEP)
ruta = np.array([p0 + (p1 - p0) * e_ for e_ in esc]); ruta[:, 2] -= 0.10 * np.sin(np.pi * esc)
qs, qprev = [], q0[0].copy()
for pw in ruta:
    s_ = R.limb_ik_world(T0, 0, hom(np.eye(3), pw))
    qprev = min(s_, key=lambda v: np.linalg.norm(v - qprev)); qs.append(qprev)
qs = np.array(qs); dt_ = tt[1] - tt[0]
qds = np.gradient(qs, dt_, axis=0); qdds = np.gradient(qds, dt_, axis=0)
Rm = (T0 @ R.T_B_M[0])[:3, :3]
g_lab = np.array([0, -9.81, 0.0])
tau_lab = np.array([Dn.inverse_dynamics(qs[k], qds[k], qdds[k], -(Rm.T @ g_lab)) for k in range(Nt)])
tau_mic = np.array([Dn.inverse_dynamics(qs[k], qds[k], qdds[k], np.zeros(3)) for k in range(Nt)])
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
for j, ax in enumerate(axs):
    ax.plot(tt, tau_lab[:, j], color="#1565C0", lw=2, label="gravedad de laboratorio")
    ax.plot(tt, tau_mic[:, j], color="#EF6C00", lw=2, ls="--", label="microgravedad")
    ax.set_title(f"Par de la articulación {j + 1}"); ax.set_xlabel("t [s]"); ax.set_ylabel("N·m"); ax.grid(alpha=.3)
axs[0].legend(fontsize=7)
save(fig, "fig11_pares_vuelo.png")
res_num["pares_vuelo"] = dict(max_lab=np.abs(tau_lab).max(0).tolist(), max_micro=np.abs(tau_mic).max(0).tolist(), T=Tv)
print("  pares máx lab:", np.abs(tau_lab).max(0).round(1), "| micro:", np.abs(tau_mic).max(0).round(1))

# ---- Fig. 12: reparto de fuerzas de agarre
lim = ContactLimits()
escen = [("4 apoyos\nmín. norma", [0, 1, 2, 3], "minnorm"), ("4 apoyos\nmín. par", [0, 1, 2, 3], "torque"),
         ("3 apoyos\nmín. norma", [1, 2, 3], "minnorm"), ("3 apoyos\nmín. par", [1, 2, 3], "torque")]
fn, tm, resum = np.full((4, 4), np.nan), np.zeros((4, 4)), []
for e_, (nom, anc, met) in enumerate(escen):
    r_ = distribute_forces(R, T0, q0, anc, metodo=met, limits=lim)
    for a_, i_ in enumerate(anc): fn[e_, i_] = np.linalg.norm(r_["F"][a_, :3])
    tm[e_] = np.abs(r_["tau"]).max(1)
    resum.append(dict(escenario=nom.replace("\n", " "), fuerza_max=float(np.nanmax(fn[e_])), tau_max=float(tm[e_].max()),
                      contacto_ok=r_["contacto_ok"], motores_ok=r_["motores_ok"], residuo=r_["residuo"]))
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
xx = np.arange(4); wd = 0.2
for i_ in range(4):
    axs[0].bar(xx + (i_ - 1.5) * wd, np.nan_to_num(fn[:, i_]), wd, color=COL["pata"][i_], label=f"pata {i_ + 1}")
    axs[1].bar(xx + (i_ - 1.5) * wd, tm[:, i_], wd, color=COL["pata"][i_], label=f"pata {i_ + 1}")
for ax, tit, yl in ((axs[0], "Fuerza de agarre por anclaje", "‖F‖ [N]"), (axs[1], "Par máximo de motor por pata", "N·m")):
    ax.set_xticks(xx); ax.set_xticklabels([e[0] for e in escen], fontsize=8); ax.set_title(tit); ax.set_ylabel(yl); ax.grid(alpha=.3, axis="y")
axs[1].axhline(lim.tau_max, color="k", ls="--", lw=1); axs[1].text(3.45, lim.tau_max + 1, "límite del motor", ha="right", fontsize=7)
axs[1].legend(fontsize=7, ncol=2)
save(fig, "fig12_reparto_agarre.png")
res_num["agarre"] = resum
print("  agarre:", [(r_["escenario"], round(r_["fuerza_max"], 1), round(r_["tau_max"], 1), r_["contacto_ok"], r_["motores_ok"]) for r_ in resum])
rz = distribute_forces(R, T0, q0, [0, 1, 2, 3], g_vec=(0, 0, 0), metodo="torque")
res_num["microgravedad_F_max"] = float(np.abs(rz["F"]).max())
json.dump(res_num, open(os.path.join(OUT, "resultados_numericos.json"), "w"), indent=1, ensure_ascii=False)

print("Listo.")
