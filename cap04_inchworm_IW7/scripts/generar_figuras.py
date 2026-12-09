"""Genera todas las figuras del capítulo en ./figuras (PNG, 200 dpi) y las cifras clave en ./figuras/resultados.json.

Uso (PyCharm o terminal, desde la raíz del proyecto):
    python scripts/generar_figuras.py            # todas (~2-3 min)
    python scripts/generar_figuras.py 5 8        # solo las figuras 5 y 8
"""
import os, sys, json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from iw7 import CubeLattice, Port, IW7, Arm, inv_hom, hom, wrap
from iw7.gait import walk, step
from iw7.assembly import pick_and_place, grasp_options, reach_map
from iw7.dynamics import FloatingStructure
from iw7.ik_numeric import ik_dls, branch_of, compare_random, near_singular_targets, track_dls
from iw7.newton_euler import LinkDynamics, JointTraj, evaluate_motion, inverse_dynamics, mass_matrix, G_TIERRA
from iw7.grasp import preload_history
from iw7.schematic import schematic_figure
from iw7.plotting import (COL, draw_lattice, draw_arm, draw_frames, draw_cell, draw_ports, equal3d, fit3d, arm_points)

OUT = os.path.join(ROOT, "figuras")
os.makedirs(OUT, exist_ok=True)
ONLY = set(int(a) for a in sys.argv[1:])
res = {}
if os.path.exists(os.path.join(OUT, "resultados.json")):
    res = json.load(open(os.path.join(OUT, "resultados.json")))


def want(n):
    return not ONLY or n in ONLY


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("  ->", name, flush=True)


TOP = lambda i, j, k: Port((i, j, k), (0, 0, 1))
SIDE = lambda i, j, k: Port((i, j, k), (1, 0, 0))
D = np.rad2deg

# ------------------------------------------------------------------ escenario base: placa 8x3x2, pasos de 2 celdas
lat = CubeLattice.box(8, 3, 2)
R = IW7(lattice=lat)
arm = R.arm
base0, tool0 = TOP(4, 1, 2), TOP(2, 1, 2)
Tb = lat.base_pose(base0, 0)
dock = R.best_docked(Tb, tool0)
q0 = dock["q"]
res["sep2_dock"] = dict(q_deg=D(q0).round(1).tolist(), margin=dock["margin"], w=dock["w"], k=dock["k"])

# ---- Fig. 1: robot IW-7 acoplado entre dos nodos de la cara superior
if want(1):
    fig = plt.figure(figsize=(6.6, 5.2)); ax = fig.add_subplot(111, projection="3d")
    draw_lattice(ax, lat, alpha=0.25)
    P1 = draw_arm(ax, R, Tb, q0, lw=5)
    draw_ports(ax, lat, [p for p in lat.ports() if p.normal == (0, 0, 1)], "#37474F", 2.5)
    ax.text(*(lat.node_pos(base0.node) + [0.35, -0.45, 0.45]), "A (base anclada)", color=COL["ancla"], fontsize=9, ha="center", weight="bold")
    ax.text(*(lat.node_pos(tool0.node) + [-0.35, -0.45, 0.55]), "B (agarre acoplado)", color=COL["libre"], fontsize=9, ha="center", weight="bold")
    fit3d(ax, np.vstack([P1, [[0, 0, 0], [4, 1.5, 1.0]]]), 0.1); ax.view_init(24, -62)
    ax.set_title("IW-7 con ambos extremos acoplados a la cara superior de una estructura de 8x3x2 cubos")
    ax.tick_params(labelsize=6.5); ax.locator_params(nbins=5)
    save(fig, "fig01_iw7_postura_acoplada.png")

# ---- Fig. 2: marcos DH
if want(3):
    qd = np.deg2rad([30, -50, 40, 70, -35, 60, 25])
    fig = plt.figure(figsize=(6.4, 5.4)); ax = fig.add_subplot(111, projection="3d")
    Ts = arm.frames(qd)
    P = np.array([T[:3, 3] for T in Ts])
    ax.plot(*P.T, "-o", color=COL["brazo"], lw=3, ms=4)
    draw_frames(ax, Ts, scale=0.14)
    S, E, W, _ = arm.key_points(qd)
    for name, p in (("S", S), ("E", E), ("W", W)):
        ax.text(*(p + 0.08), name, color="#6A1B9A", fontsize=10, weight="bold")
    c = P.mean(0); equal3d(ax, c, 0.95); ax.tick_params(labelsize=7)
    ax.set_title("Marcos Denavit-Hartenberg del brazo 7R (0 = base, 7 = placa libre; S, E, W = hombro, codo, muñeca)")
    save(fig, "fig03_marcos_dh.png")

# ---- Fig. 3: círculo del codo (movimiento propio) con la placa libre inmóvil
if want(4):
    T_t = inv_hom(Tb) @ lat.port_pose(tool0, dock["k"])
    fig = plt.figure(figsize=(7.2, 5.6)); ax = fig.add_subplot(111, projection="3d")
    draw_lattice(ax, lat, alpha=0.35)
    orb = arm.elbow_orbit(T_t, 120)
    orbw = (Tb[:3, :3] @ orb.T).T + Tb[:3, 3]
    ax.plot(*orbw.T, "--", color="#6A1B9A", lw=1.5, label="círculo del codo (ψ de −180° a 180°)")
    n_shown, shown = 0, []
    for psi in np.deg2rad(np.arange(-180, 180, 15)):
        sols = [q for q in arm.ik(T_t, psi) if R.arm_clearance(Tb, q) > 0]
        if sols:
            shown.append((psi, max(sols, key=arm.limit_margin)))
    cm = plt.cm.viridis
    for i, (psi, q) in enumerate(shown):
        draw_arm(ax, R, Tb, q, color=cm(i / max(len(shown) - 1, 1)), lw=1.8, alpha=0.85, hubs=False)
        ax.plot(*arm_points(R, Tb, q)[2], "o", color=cm(i / max(len(shown) - 1, 1)), ms=4)
    ax.legend(loc="upper left", fontsize=8)
    equal3d(ax, [2.0, 0.75, 1.0], 1.5); ax.view_init(24, -58); ax.tick_params(labelsize=6.5)
    ax.set_title("Misma pose de la placa libre, distintos ángulos de brazo ψ factibles (sin colisión ni topes)")
    res["fig3"] = dict(n_psi_factibles=len(shown), paso_psi_deg=15)
    save(fig, "fig04_circulo_codo.png")

# ---- Fig. 4: intervalos factibles de ψ por rama y margen articular
if want(5):
    psis, ok = R.feasible_psi_intervals(Tb, tool0, k=dock["k"], n_psi=360)
    T_t = inv_hom(Tb) @ lat.port_pose(tool0, dock["k"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0), constrained_layout=True)
    names = ["codo+ / hombro 1 / muñeca 1", "codo+ / hombro 1 / muñeca 2", "codo+ / hombro 2 / muñeca 1", "codo+ / hombro 2 / muñeca 2",
             "codo− / hombro 1 / muñeca 1", "codo− / hombro 1 / muñeca 2", "codo− / hombro 2 / muñeca 1", "codo− / hombro 2 / muñeca 2"]
    ax = axs[0]
    lim_ok = np.array([any(np.all(np.abs(q) <= arm.p.q_lim + 1e-9) for q in arm.ik(T_t, psi, only_valid=False)) for psi in psis])
    col_ok = np.array([R.arm_clearance(Tb, arm.ik(T_t, psi, only_valid=False)[0]) > 0 for psi in psis])
    for row, (m, lab, c) in enumerate(((lim_ok & col_ok, "ambas", "#2E7D32"), (col_ok, "sin colisión con la estructura", "#00838F"),
                                        (lim_ok, "dentro de los límites articulares", "#EF6C00"))):
        ax.fill_between(D(psis), row, row + 0.8, where=m, color=c, step="mid", alpha=0.9)
    ax.set_yticks([0.4, 1.4, 2.4]); ax.set_yticklabels(["ambas", "sin colisión con\nla estructura", "dentro de los\nlímites articulares"], fontsize=8)
    ax.set_xlabel("ángulo de brazo ψ [°]"); ax.set_xlim(-180, 180)
    ax.set_title("(a) ψ factibles: topes articulares y colisión (las 8 ramas comparten E)")
    cov = ok.any(axis=0).mean() * 100
    ax = axs[1]
    mg = np.full((8, len(psis)), np.nan)
    for i, psi in enumerate(psis):
        for b, q in enumerate(arm.ik(T_t, psi, only_valid=False)):
            if ok[b, i]:
                mg[b, i] = arm.limit_margin(q)
    for b in range(8):
        if np.isfinite(mg[b]).any():
            ax.plot(D(psis), mg[b], ".", ms=2.5 + (7 - b) * 0.3, color=COL["ppal"][b % 7], label=names[b])
    ax.set_xlabel("ángulo de brazo ψ [°]"); ax.set_ylabel("margen articular normalizado")
    ax.set_title("(b) margen a los topes de cada rama (se agrupan en pocas curvas)"); ax.grid(alpha=0.3); ax.set_xlim(-180, 180)
    ax.legend(fontsize=6, ncol=2, loc="lower center", markerscale=2)
    res["fig4"] = dict(cobertura_psi_pct=float(cov), ramas_con_solucion=int(ok.any(axis=1).sum()),
                       margen_max=float(np.nanmax(mg)))
    save(fig, "fig05_psi_factible.png")

# ---- Fig. 5: mapa de nodos alcanzables desde un anclaje
if want(6):
    big = CubeLattice.box(10, 10, 1)
    Rb = IW7(lattice=big)
    bport = TOP(5, 5, 1)
    Tbb = big.base_pose(bport, 0)
    grid = np.full((11, 11), np.nan)
    t = time.time()
    for i in range(11):
        for j in range(11):
            if (i, j) == (5, 5):
                continue
            s = Rb.best_docked(Tbb, TOP(i, j, 1), n_psi=24)
            if s is not None:
                grid[i, j] = s["margin"]
    print("   mapa de nodos:", round(time.time() - t, 1), "s", flush=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    pitch = big.pitch
    im = ax.imshow(grid.T, origin="lower", extent=[-0.5 * pitch, 10.5 * pitch, -0.5 * pitch, 10.5 * pitch], cmap="viridis", vmin=0)
    ax.plot(5 * pitch, 5 * pitch, "s", color=COL["ancla"], ms=9, label="base anclada")
    for r, ls in ((arm.p.L1 + arm.p.L2, "--"), (abs(arm.p.L1 - arm.p.L2), ":")):
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(5 * pitch + r * np.cos(th), 5 * pitch + r * np.sin(th), ls, color="w", lw=1)
    ax.set_xlim(-0.25, 5.25); ax.set_ylim(-0.25, 5.25)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_aspect("equal")
    cb = fig.colorbar(im, ax=ax, shrink=0.85); cb.set_label("mejor margen articular (gris = inalcanzable)")
    im.cmap.set_bad("#ECEFF1")
    ax.set_title("Nodos de la cara superior que el extremo libre puede acoplar\n(base en el centro; mejor de 4 giros x ángulo de brazo)", fontsize=9)
    ax.legend(loc="upper right", fontsize=8)
    reach = np.isfinite(grid)
    dist = np.array([[np.hypot(i - 5, j - 5) * pitch for j in range(11)] for i in range(11)])
    res["fig5"] = dict(nodos_alcanzables=int(reach.sum()), nodos_totales=120,
                       dist_min=float(dist[reach].min()), dist_max=float(dist[reach].max()),
                       mejor_margen=float(np.nanmax(grid)))
    save(fig, "fig06_mapa_nodos_alcanzables.png")

# ---- Fig. 6: ciclo de marcha plano (2 pasos) + articulaciones
if want(7):
    lat6 = CubeLattice.box(12, 3, 2); R6 = IW7(lattice=lat6)
    base, tool = TOP(5, 1, 2), TOP(3, 1, 2)
    Tb6 = lat6.base_pose(base, 0)
    d6 = R6.best_docked(Tb6, tool)
    t = time.time()
    steps, fin = walk(R6, Tb6, d6["q"], base, tool, [TOP(7, 1, 2), TOP(9, 1, 2)])
    print("   marcha plana:", round(time.time() - t, 1), "s", flush=True)
    fig = plt.figure(figsize=(11, 6.6))
    ax = fig.add_subplot(2, 1, 1)                       # vista lateral (x-z): la marcha es plana
    ax.add_patch(plt.Rectangle((0, 0), 6.0, 1.0, fc=COL["estructura"], ec=COL["borde"]))
    cols = [COL["brazo"], COL["brazo2"]]
    for si, s in enumerate(steps):
        fr = s["frames"]
        for fi in range(0, len(fr), 3):
            P = arm_points(R6, fr[fi]["T_W0"], fr[fi]["q"])
            ax.plot(P[:, 0], P[:, 2], "-", color=cols[si], lw=1.6, alpha=0.25 + 0.7 * fi / (len(fr) - 1))
        P = arm_points(R6, fr[-1]["T_W0"], fr[-1]["q"])
        ax.plot(P[:, 0], P[:, 2], "-", color=cols[si], lw=2.4)
        ax.plot(*np.array([[f["tool"][0, 3], f["tool"][2, 3]] for f in fr]).T, ":", color=cols[si], lw=1.4)
    for n, i in enumerate((3, 5, 7, 9)):
        ax.plot(i * 0.5, 1.0, "s", color="#C62828", ms=7); ax.text(i * 0.5, 0.82, f"pie {n}", fontsize=8, ha="center")
    ax.set_xlim(0.8, 5.4); ax.set_ylim(0.7, 2.1); ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
    ax.set_title("(a) Marcha por agarres alternos, vista lateral: paso 1 (azul) y paso 2 (naranja); punteado = trayectoria de la placa libre", fontsize=9)
    ax = fig.add_subplot(2, 2, 3)
    allq = np.vstack([np.array([f["q"] for f in s["frames"]]) for s in steps])
    nb = len(steps[0]["frames"])
    for j in range(7):
        ax.plot(D(allq[:, j]), color=COL["ppal"][j], label=f"q{j + 1}")
    ax.axvline(nb - 0.5, color="k", lw=0.8)
    ax.text(nb - 0.5, ax.get_ylim()[1], " alternar agarre", fontsize=7.5, va="top")
    ax.set_xlabel("cuadro"); ax.set_ylabel("ángulo [°]"); ax.legend(ncol=7, fontsize=7, loc="lower center")
    ax.set_title("(b) Ángulos articulares (tras el corte: q' = q invertida)"); ax.grid(alpha=0.3)
    ax = fig.add_subplot(2, 2, 4)
    mgs = [arm.limit_margin(q) for q in allq]
    cl = [f["clearance"] for s in steps for f in s["frames"]]
    ax.plot(mgs, color="#6A1B9A", label="margen articular"); ax.set_ylabel("margen articular (0 = tope)")
    ax2 = ax.twinx(); ax2.plot(cl, color="#00838F", label="holgura con la estructura"); ax2.set_ylabel("holgura [m]")
    ax.axvline(nb - 0.5, color="k", lw=0.8); ax.set_xlabel("cuadro"); ax.grid(alpha=0.3)
    ax.set_title("(c) Margen a los topes y holgura a lo largo de la marcha")
    fig.tight_layout()
    res["fig6"] = dict(pasos=[dict(ok=bool(s["ok"]), k=int(s["k"]), margen_min=float(s["margin"]), lift=float(s["lift"]),
                                   holgura_min=float(min(f["clearance"] for f in s["frames"]))) for s in steps],
                       q_max_deg=D(np.abs(allq).max(0)).round(0).tolist())
    # reacción de la estructura con el mismo q(t)
    qs = np.array([f["q"] for f in steps[0]["frames"]])
    reac = {}
    for sc in (1, 2, 4, 8, 16, 32):
        for pm in (0.0, 2.0):
            fs = FloatingStructure(R6, base, 0, payload_mass=pm, mass_scale=sc)
            poses, com = fs.simulate(qs, 4.0)
            reac[f"{sc}_{pm}"] = fs.reaction(poses) + (float(np.linalg.norm(com[-1] - com[0])),)
    res["reaccion"] = reac
    res["estructura_6"] = dict(masa=lat6.mass(), celdas=len(lat6.cells))
    save(fig, "fig07_ciclo_marcha.png")

# ---- Fig. 7: esquinas convexa y cóncava
if want(8):
    fig = plt.figure(figsize=(12, 6.4))
    # convexa
    latv = CubeLattice.box(8, 3, 4); Rv = IW7(lattice=latv)
    bse, tl = TOP(5, 1, 4), TOP(3, 1, 4)
    Tv = latv.base_pose(bse, 0); dv = Rv.best_docked(Tv, tl)
    t = time.time()
    sv, _ = walk(Rv, Tv, dv["q"], bse, tl, [TOP(7, 1, 4), SIDE(8, 1, 3), SIDE(8, 1, 1)])
    print("   esquina convexa:", round(time.time() - t, 1), "s", flush=True)
    # cóncava
    cells = [(i, j, 0) for i in range(8) for j in range(3)] + [(0, j, k) for j in range(3) for k in range(1, 5)]
    latc = CubeLattice(cells); Rc = IW7(lattice=latc)
    F = lambda i: Port((i, 1, 1), (0, 0, 1)); Wl = lambda k: Port((1, 1, k), (1, 0, 0))
    Tc = latc.base_pose(F(4), 0); dc = Rc.best_docked(Tc, F(2))
    sc_, _ = walk(Rc, Tc, dc["q"], F(4), F(2), [Wl(3), Wl(5)])
    for idx, (L_, R_, S_, ttl, feet, cen, rr, view) in enumerate([
            (latv, Rv, sv, "(a) Esquina convexa: de la cara superior a la lateral", [TOP(3, 1, 4), TOP(5, 1, 4), TOP(7, 1, 4), SIDE(8, 1, 3), SIDE(8, 1, 1)], [3.2, 0.75, 1.9], 2.6, (18, -70)),
            (latc, Rc, sc_, "(b) Esquina cóncava: del suelo a la pared", [F(2), F(4), Wl(3), Wl(5)], [1.6, 0.75, 1.6], 2.4, (18, -55))]):
        ax = fig.add_subplot(1, 2, idx + 1, projection="3d")
        draw_lattice(ax, L_, alpha=0.4)
        for si, s in enumerate(S_):
            fr = s["frames"]
            for fi in (0, len(fr) // 2, len(fr) - 1):
                draw_arm(ax, R_, fr[fi]["T_W0"], fr[fi]["q"], color=COL["ppal"][si], lw=1.6, alpha=0.3 + 0.6 * fi / (len(fr) - 1), hubs=False)
            ax.plot(*np.array([f["tool"][:3, 3] for f in fr]).T, ":", color=COL["ppal"][si], lw=1.3)
        for n, p in enumerate(feet):
            pos = L_.node_pos(p.node) + 0.07 * np.array(p.normal)
            ax.plot(*pos, "o", color="#C62828", ms=5)
            ax.text(*(pos + 0.12 * np.array(p.normal)), str(n), fontsize=8, weight="bold")
        allp = np.vstack([np.array([f["tool"][:3, 3] for f in s["frames"]]) for s in S_] + [L_.node_pos(p.node)[None] for p in feet]
                         + [arm_points(R_, f["T_W0"], f["q"]) for s in S_ for f in s["frames"][::4]])
        fit3d(ax, allp, 0.2); ax.view_init(*view); ax.tick_params(labelsize=6); ax.set_title(ttl, fontsize=9)
    fig.tight_layout()
    res["fig7"] = dict(convexa=[dict(ok=bool(s["ok"]), margen=float(s["margin"]), lift=float(s["lift"])) for s in sv],
                       concava=[dict(ok=bool(s["ok"]), margen=float(s["margin"]), lift=float(s["lift"])) for s in sc_])
    save(fig, "fig08_esquinas.png")

# ---- Fig. 8: recoger y colocar
if want(9):
    depot, site = (1, 1, 2), (5, 1, 2)
    t = time.time()
    pp = pick_and_place(R, Tb, q0, depot, site)
    print("   recoger/colocar:", round(time.time() - t, 1), "s  ok =", pp["ok"], flush=True)
    assert pp["ok"]
    go_d, go_s = grasp_options(R, Tb, depot, 36), grasp_options(R, Tb, site, 36)
    cells = [(i, j, 2) for i in range(8) for j in range(3)]
    t = time.time(); rm = reach_map(R, Tb, cells, n_psi=18); print("   mapa de celdas:", round(time.time() - t, 1), "s", flush=True)
    fig = plt.figure(figsize=(13, 4.8))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    draw_lattice(ax, lat, alpha=0.4)
    draw_cell(ax, depot, lat.pitch, COL["cubo_dep"], 0.9); draw_cell(ax, site, lat.pitch, COL["cubo_sitio"], 0.25)
    for key, c in (("approach", "#90A4AE"), ("carry", COL["brazo"])):
        seg = pp[key]
        for fi in (0, len(seg) // 2, len(seg) - 1):
            draw_arm(ax, R, Tb, seg[fi][0], color=c, lw=1.6, alpha=0.4 + 0.5 * fi / (len(seg) - 1), hubs=False)
    draw_arm(ax, R, Tb, q0, color="#37474F", lw=1.6, alpha=0.5, hubs=False)
    fit3d(ax, [[0.3, 0.0, 0.0], [3.7, 1.5, 2.3]], 0.0); ax.view_init(22, -65); ax.tick_params(labelsize=6)
    ax.set_title("(a) Depósito (naranja), sitio (verde) y arco de transporte", fontsize=9)
    ax = fig.add_subplot(1, 3, 2)
    ax.bar(np.arange(24) - 0.2, [o["n"] for o in go_d], 0.4, color=COL["cubo_dep"], label="depósito")
    ax.bar(np.arange(24) + 0.2, [o["n"] for o in go_s], 0.4, color=COL["cubo_sitio"], label="sitio")
    ax.set_xlabel("orientación de agarre (0-23)"); ax.set_ylabel("soluciones válidas sin colisión")
    ax.set_title("(b) Las 24 formas de sujetar el cubo", fontsize=9); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax = fig.add_subplot(1, 3, 3)
    M = np.array([[rm[(i, j, 2)] for i in range(8)] for j in range(3)])
    im = ax.imshow(M, origin="lower", cmap="YlGn", vmin=0, vmax=24, extent=[0, 4, 0, 1.5])
    for j in range(3):
        for i in range(8):
            ax.text((i + 0.5) * 0.5, (j + 0.5) * 0.5, str(M[j, i]), ha="center", va="center", fontsize=8)
    ax.plot(2.0, 0.75, "s", color=COL["ancla"], ms=8); ax.text(2.0, 0.9, "base", color=COL["ancla"], fontsize=7.5, ha="center")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_aspect("equal")
    ax.set_title("(c) Orientaciones de agarre alcanzables por celda\n(capa de celdas sobre la cara superior)", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    res["fig8"] = dict(ok=bool(pp["ok"]), g_pick=int(pp["pick"]["g"]), g_place=int(pp["place"]["g"]),
                       n_validas_pick=int(pp["pick"]["n"]), n_validas_place=int(pp["place"]["n"]),
                       grasps_alcanzables_depot=int(sum(o["n"] > 0 for o in go_d)),
                       grasps_alcanzables_site=int(sum(o["n"] > 0 for o in go_s)),
                       mapa=M.tolist(), q_pick_deg=D(pp["q_pick"]).round(0).tolist(), q_place_deg=D(pp["q_place"]).round(0).tolist())
    save(fig, "fig09_recoger_colocar.png")

# ---- Fig. 9: reacción de la estructura flotante
if want(10):
    r = res["reaccion"]
    sc = np.array([1, 2, 4, 8, 16, 32])
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for ax, idx, lab in ((axs[0], 0, "desplazamiento de la estructura [m]"), (axs[1], 1, "giro de la estructura [°]")):
        for pm, st in ((0.0, "o-"), (2.0, "s--")):
            y = np.array([r[f"{s}_{pm}"][idx] for s in sc])
            ax.loglog(sc * res["estructura_6"]["masa"], y, st, label=f"carga {pm:.0f} kg")
        y0 = r["1_0.0"][idx]
        ax.loglog(sc * res["estructura_6"]["masa"], y0 / sc, ":", color="k", label="∝ 1/M")
        ax.set_xlabel("masa de la estructura [kg]"); ax.set_ylabel(lab); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    axs[0].set_title("(a) Traslación tras un paso"); axs[1].set_title("(b) Rotación tras un paso")
    save(fig, "fig10_estructura_flotante.png")

# ---- Fig. 2: esquema cinemático simplificado (fondo oscuro)
if want(2):
    lat_s = CubeLattice.box(4, 2, 1)
    q_s = schematic_figure(os.path.join(OUT, "fig02_modelo_simplificado.png"), Arm(), lat_s, TOP(1, 1, 1), TOP(3, 1, 1))
    res["fig2"] = dict(q_deg=D(q_s).round(1).tolist())
    print("  -> fig02_modelo_simplificado.png", flush=True)

# ---- Fig. 11: IK numérica DLS frente a la analítica
if want(11):
    arm = Arm()
    cmp = compare_random(arm, n=200, seed=0)
    meths = list(cmp["methods"])
    rng = np.random.default_rng(3)
    # (a) convergencia en un blanco típico
    while True:
        q_t = arm.random_q(rng); T_t = arm.fk(q_t); q_s = arm.random_q(rng)
        rr = {m: ik_dls(arm, T_t, q_s, trace=True, **kw) for m, kw in
              (("pinv (λ=0)", dict(lam=0.0)), ("DLS λ=0.05", dict(lam=0.05)), ("DLS λ=0.2", dict(lam=0.2)), ("DLS adaptativo", dict(damping="adaptive")))}
        if all(r["ok"] for r in rr.values()) and min(r["iters"] for r in rr.values()) > 12:
            break
    # (d) cerca de la singularidad de codo (semilla = solución analítica + ruido)
    deltas = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
    tg = near_singular_targets(arm, deltas)
    rng2 = np.random.default_rng(5)
    sing = {m: [] for m in ("pinv (λ=0)", "DLS λ=0.05", "DLS adaptativo")}
    kws = {"pinv (λ=0)": dict(lam=0.0), "DLS λ=0.05": dict(lam=0.05), "DLS adaptativo": dict(damping="adaptive")}
    for d_, T_ in tg:
        qa = arm.ik(T_, 0.0)[0]
        runs = [(m, [ik_dls(arm, T_, np.clip(qa + rng2.normal(size=7) * 0.15, arm.p.q_min, arm.p.q_max), max_iter=100, **kw) for _ in range(30)]) for m, kw in kws.items()]
        for m, rs in runs:
            sing[m].append((d_, float(np.mean([r["ok"] for r in rs])), float(np.median([r["iters"] for r in rs]))))
    fig, axs = plt.subplots(2, 2, figsize=(9.6, 7.0))
    ax = axs[0, 0]
    for (m, r), c in zip(rr.items(), COL["ppal"]):
        ax.semilogy([max(a, b) for a, b in r["hist"]], color=c, lw=1.6, label=f"{m} ({r['iters']} it.)")
    ax.axhline(1e-6, color="k", ls=":", lw=0.8); ax.set_xlabel("iteración"); ax.set_ylabel("error de pose (máx. de m, rad)")
    ax.set_title("(a) Convergencia en un blanco alcanzable"); ax.legend(fontsize=7.5); ax.grid(alpha=0.3, which="both")
    ax = axs[0, 1]
    x = np.arange(len(meths)); w = 0.38
    ax.bar(x - w / 2, [100 * cmp["methods"][m]["aleatoria"]["exito"] for m in meths], w, color=COL["ppal"][0], label="semilla aleatoria")
    ax.bar(x + w / 2, [100 * cmp["methods"][m]["cercana"]["exito"] for m in meths], w, color=COL["ppal"][1], label="semilla a ~20° de la solución")
    ax.set_xticks(x); ax.set_xticklabels([m.replace("DLS ", "DLS\n").replace(" (", "\n(") for m in meths], fontsize=7.5)
    ax.set_ylabel("convergencia [%]"); ax.set_ylim(0, 105); ax.set_title("(b) Tasa de éxito (200 blancos)"); ax.legend(fontsize=7.5, loc="lower left"); ax.grid(alpha=0.3, axis="y")
    ax = axs[1, 0]
    rams = cmp["methods"]["DLS λ=0.05"]["aleatoria"]["ramas"]
    cnt = np.array([sum(1 for r in rams if r == b) for b in range(8)])
    ax.bar(range(8), cnt, color=COL["ppal"][2])
    ax.set_xticks(range(8)); ax.set_xticklabels(["+++", "++−", "+−+", "+−−", "−++", "−+−", "−−+", "−−−"], fontsize=8)
    ax.set_xlabel("rama analítica (codo, hombro, muñeca)"); ax.set_ylabel("soluciones DLS"); ax.set_title("(c) Rama a la que llega DLS desde semillas aleatorias"); ax.grid(alpha=0.3, axis="y")
    ax = axs[1, 1]
    for (m, v), c in zip(sing.items(), COL["ppal"]):
        ax.semilogx([a[0] for a in v], [100 * a[1] for a in v], "o-", color=c, label=m)
    ax.invert_xaxis(); ax.set_xlabel("δ = L₁+L₂ − |SW|  [m]  (→ singularidad de codo)"); ax.set_ylabel("convergencia en 100 it. [%]")
    ax.set_title("(d) Cerca de la singularidad de codo"); ax.legend(fontsize=7.5); ax.grid(alpha=0.3, which="both"); ax.set_ylim(-3, 103)
    fig.tight_layout(); save(fig, "fig11_ik_dls_vs_analitica.png")
    # seguimiento de una trayectoria de paso: analítica (DP) frente a DLS con arranque en caliente
    lat8 = CubeLattice.box(8, 3, 2); rb8 = IW7(lattice=lat8)
    T80 = lat8.base_pose(TOP(4, 1, 2)); q80 = rb8.best_docked(T80, TOP(2, 1, 2))["q"]
    st = step(rb8, T80, q80, TOP(6, 1, 2), n=40)
    poses = [inv_hom(T80) @ f["tool"] for f in st["frames"]]
    Qa = np.array([f["q"] for f in st["frames"]])
    t0 = time.perf_counter(); trk = track_dls(arm, poses, Qa[0], lam=0.02, max_iter=60, k_null=0.0); t_dls = time.perf_counter() - t0
    Qd = np.array([r["q"] for r in trk])
    res["fig11"] = dict(comparacion={m: {t: {k: v for k, v in d.items() if k != "ramas"} for t, d in row.items()} for m, row in cmp["methods"].items()},
                        t_analitica_1psi_ms=cmp["t_analitica_1psi_ms"], t_analitica_barrido72_ms=cmp["t_analitica_barrido72_ms"],
                        singular={m: v for m, v in sing.items()},
                        seguimiento=dict(n=len(poses), ok=int(sum(r["ok"] for r in trk)), iters_medios=float(np.mean([r["iters"] for r in trk])),
                                         t_ms_por_pose=1e3 * t_dls / len(poses),
                                         dif_max_vs_analitica_deg=float(D(np.abs(Qd - Qa).max())), dif_psi_max_deg=float(max(abs(D(wrap(arm.arm_angle(a) - arm.arm_angle(b)))) for a, b in zip(Qd, Qa))),
                                         err_max=float(max(max(r["err_p"], r["err_r"]) for r in trk))))

# ---- Fig. 12: dinámica Newton-Euler y fuerzas de agarre en el transporte de un cubo
if want(12):
    arm = Arm()
    lat8 = CubeLattice.box(8, 3, 2); rb8 = IW7(lattice=lat8)
    T80 = lat8.base_pose(TOP(4, 1, 2)); q80 = rb8.best_docked(T80, TOP(2, 1, 2))["q"]
    pp = pick_and_place(rb8, T80, q80, (1, 1, 2), (5, 1, 2))
    C = np.array([r[0] for r in pp["carry"]]); A = np.array([r[0] for r in pp["approach"]])
    m_c, edge = 2.0, lat8.pitch
    dyn_c = LinkDynamics(arm, payload=m_c, cube_edge=edge)
    Tc = 30.0
    run = evaluate_motion(arm, dyn_c, JointTraj(C, Tc), n=150)
    Pc, Pd = preload_history(run, m_c, edge)
    sweep = []
    for T_ in (10, 15, 20, 30, 45, 60, 90, 120):
        r_ = evaluate_motion(arm, dyn_c, JointTraj(C, T_), n=80); pc, pdk = preload_history(r_, m_c, edge)
        sweep.append((T_, float(np.abs(r_["tau"]).max()), float(np.linalg.norm(r_["F"], axis=1).max()), float(np.linalg.norm(r_["M"], axis=1).max()), float(pc.max()), float(pdk.max())))
    sweep = np.array(sweep)
    # carga estática en tierra, para contraste (misma postura de colocación, brazo quieto)
    tau_g = max(np.abs(inverse_dynamics(arm, dyn_c, q, np.zeros(7), np.zeros(7), G_TIERRA)).max() for q in C)
    fig, axs = plt.subplots(2, 2, figsize=(9.6, 7.0))
    ax = axs[0, 0]
    for j in range(7):
        ax.plot(run["t"], run["tau"][:, j], color=COL["ppal"][j], lw=1.4, label=f"τ{j + 1}")
    ax.set_xlabel("t [s]"); ax.set_ylabel("par articular [N·m]"); ax.set_title(f"(a) Pares articulares (cubo de {m_c:.0f} kg, {Tc:.0f} s)"); ax.legend(ncol=4, fontsize=7.5); ax.grid(alpha=0.3)
    ax = axs[0, 1]
    ax.plot(run["t"], np.linalg.norm(run["F"], axis=1), color=COL["ppal"][0], lw=1.6, label="|F| fuerza [N]")
    ax.set_xlabel("t [s]"); ax.set_ylabel("fuerza sobre el nodo [N]", color=COL["ppal"][0]); ax.grid(alpha=0.3)
    ax2 = ax.twinx(); ax2.plot(run["t"], np.linalg.norm(run["M"], axis=1), color=COL["ppal"][2], lw=1.6, label="|M| momento [N·m]")
    ax2.set_ylabel("momento sobre el nodo [N·m]", color=COL["ppal"][2]); ax.set_title("(b) Carga que el brazo transmite al nodo anclado")
    ax = axs[1, 0]
    ax.plot(run["t"], Pd, color=COL["ppal"][3], lw=1.6, label="precarga del anclaje (4 cerrojos, s = 0,20 m)")
    ax.plot(run["t"], Pc, color=COL["ppal"][1], lw=1.6, label="precarga de la pinza del cubo (s = 0,15 m)")
    ax.set_xlabel("t [s]"); ax.set_ylabel("precarga mínima P_req [N]"); ax.set_title("(c) Fuerza de agarre necesaria (μ = 0,35)"); ax.legend(fontsize=7.5); ax.grid(alpha=0.3)
    ax = axs[1, 1]
    for k, (nm, c) in enumerate((("par articular máx. [N·m]", COL["ppal"][0]), ("|F| en el nodo [N]", COL["ppal"][1]), ("|M| en el nodo [N·m]", COL["ppal"][2]), ("P_req pinza [N]", COL["ppal"][4]), ("P_req anclaje [N]", COL["ppal"][3]))):
        ax.loglog(sweep[:, 0], sweep[:, 1 + k], "o-", color=c, ms=3.5, label=nm)
    ax.loglog(sweep[:, 0], sweep[0, 5] * (sweep[0, 0] / sweep[:, 0]) ** 2, "k:", lw=1, label="∝ 1/T²")
    ax.set_xlabel("duración del transporte T [s]"); ax.set_ylabel("valor máximo"); ax.set_title("(d) Escala con la duración"); ax.legend(fontsize=7.2, ncol=2); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); save(fig, "fig12_dinamica_agarre.png")
    res["fig12"] = dict(ok=bool(pp["ok"]), T=Tc, masa_movil=dyn_c.total_mass, tau_max_Nm=np.abs(run["tau"]).max(0).round(3).tolist(),
                        F_max=float(np.linalg.norm(run["F"], axis=1).max()), M_max=float(np.linalg.norm(run["M"], axis=1).max()),
                        P_anclaje_max=float(Pd.max()), P_pinza_max=float(Pc.max()), barrido=sweep.tolist(), tau_max_estatico_1g=float(tau_g),
                        qd_max_deg_s=float(D(np.abs(run["qd"]).max())))

# ---- Fig. 13: arquitectura del código
if want(13):
    fig, ax = plt.subplots(figsize=(8.4, 4.0)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5)

    def box(x, y, w, h, t, c):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=c, ec="#37474F", lw=1))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="#37474F", lw=1))
    box(0.1, 3.6, 2.2, 0.9, "transforms.py\nSO(3), SE(3), DH,\ngrupo del cubo", "#E3F2FD")
    box(2.7, 3.6, 2.2, 0.9, "arm.py\nFK, J, IK con ψ,\ninversión de cadena", "#E3F2FD")
    box(5.3, 3.6, 2.2, 0.9, "lattice.py\ncubos, nodos, puertos,\ncolisión, inercia", "#E8F5E9")
    box(2.7, 2.2, 4.8, 0.8, "robot.py  (IW7)\nagarre doble, alternar agarre, holgura", "#FFF3E0")
    box(0.1, 0.4, 2.0, 1.1, "gait.py\narco de compás,\nDP sobre ψ,\nmarcha", "#F3E5F5")
    box(2.25, 0.4, 2.0, 1.1, "assembly.py\n24 agarres,\nrecoger y colocar", "#F3E5F5")
    box(4.4, 0.4, 1.7, 1.1, "dynamics.py\nestructura\nflotante, J*", "#F3E5F5")
    box(6.25, 0.4, 1.7, 1.1, "newton_euler.py\nRNEA, M(q),\ncarga en anclaje", "#FCE4EC")
    box(8.1, 0.4, 1.8, 1.1, "grasp.py\nprecarga mínima\n(fricción)", "#FCE4EC")
    box(0.1, 2.2, 2.3, 0.8, "ik_numeric.py\nDLS vs analítica", "#FCE4EC")
    box(8.0, 3.6, 1.9, 0.9, "plotting.py\nschematic.py", "#ECEFF1")
    for a, b in (((2.3, 4.05), (2.7, 4.05)), ((3.8, 3.6), (4.2, 3.0)), ((6.4, 3.6), (6.0, 3.0)),
                 ((3.0, 3.6), (1.9, 3.0)), ((3.2, 2.2), (1.1, 1.5)), ((4.2, 2.2), (3.3, 1.5)), ((5.2, 2.2), (5.2, 1.5)),
                 ((7.95, 0.95), (8.1, 0.95))):
        arrow(a, b)
    ax.text(5, 4.85, "Arquitectura del paquete iw7 (las flechas indican «usa a»)", ha="center", fontsize=9, weight="bold")
    save(fig, "fig13_arquitectura_codigo.png")

json.dump(res, open(os.path.join(OUT, "resultados.json"), "w"), indent=1, default=float)
print("Listo. Figuras y resultados en", OUT)
