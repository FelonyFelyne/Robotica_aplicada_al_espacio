"""Figuras del capítulo 7. Uso:  python scripts/generar_figuras.py [n1 n2 ...]   (sin argumentos: todas)

Las figuras 3, 4(parte), 6, 9 y 10 (series) ejecutan simulaciones puntuales; las demás leen figuras/resultados_mc.json
(producido por montecarlo.py). Los números del caso de estudio se guardan en figuras/resultados.json."""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch, Polygon, Wedge

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
from vo.sim import SimCfg, run, make_path, make_lanes
from vo.terrain import Terrain, make_spec, CLASSES
from vo.sensors import Stereo, DepthSensor, body_pose, T_BS
from vo.frontend import match_unguided, match_guided, rigid_ransac
from vo.posegraph import solve_policy, POLICIES
from vo.transforms import inv_hom, se2_rel

FIG = os.path.join(HERE, "..", "figuras")
MC = os.path.join(FIG, "resultados_mc.json")
CASO = os.path.join(FIG, "resultados.json")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
C = dict(odom="#7a7a7a", vo="#1f6fb4", icp="#e07b00", fusion="#1a8f4f", verdad="#222222", malo="#c0392b", bueno="#1a8f4f")
NAME = dict(odom="Ruedas+giróscopo", vo="VO estéreo", icp="ICP profundidad", fusion="Fusión VO+ICP+ruedas")
TN = dict(rocoso="Rocoso", dunas="Dunas", regolito="Regolito", mixto="Mixto")
TERR = ["rocoso", "dunas", "regolito", "mixto"]


def mc():
    return json.load(open(MC))


def caso():
    return json.load(open(CASO)) if os.path.exists(CASO) else {}


def save_caso(k, v):
    d = caso(); d[k] = v
    json.dump(d, open(CASO, "w"), indent=1)


def savefig(fig, name):
    fig.savefig(os.path.join(FIG, name)); plt.close(fig); print("ok", name)


def box(ax, xy, wh, text, fc="#e8eef6", ec="#1f4e79", fs=8, bold=False):
    ax.add_patch(Rectangle(xy, *wh, fc=fc, ec=ec, lw=1.0, zorder=2))
    ax.text(xy[0] + wh[0] / 2, xy[1] + wh[1] / 2, text, ha="center", va="center", fontsize=fs, zorder=3, fontweight="bold" if bold else None)


def arrow(ax, p, q, c="#333", lw=1.0, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, color=c, lw=lw, ls=ls, zorder=4))


# ---------------------------------------------------------------------------------------------- Fig 1: modelo simplificado
def fig01():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw=dict(width_ratios=[1.15, 1]))
    # (a) vista lateral
    a.set_aspect("equal"); a.axis("off"); a.set_title("(a) Vista lateral: rover y montaje del sensor", fontsize=9)
    a.plot([-1.6, 4.5], [0, 0], color="#6b5b45", lw=2)
    for x in np.arange(-1.4, 4.4, 0.25):
        a.plot([x, x - 0.12], [0, -0.1], color="#6b5b45", lw=0.8)
    a.add_patch(Rectangle((-0.8, 0.25), 1.6, 0.35, fc="#cfd8e3", ec="#1f4e79", lw=1.2))
    for x in (-0.55, 0.0, 0.55):
        a.add_patch(Circle((x, 0.2), 0.2, fc="#555", ec="k"))
    a.plot([0.35, 0.35], [0.6, 1.0], color="#1f4e79", lw=2)
    cam = np.array([0.35, 1.0])
    a.add_patch(Rectangle((cam[0] - 0.1, cam[1] - 0.06), 0.28, 0.12, fc="#1f6fb4", ec="k", lw=1.0, zorder=5))
    pitch = np.deg2rad(25); half = np.deg2rad(24)
    for sgn in (-1, 1):
        ang = -pitch + sgn * half
        L = 4.6
        a.plot([cam[0], cam[0] + L * np.cos(ang)], [cam[1], cam[1] + L * np.sin(ang)], color="#1f6fb4", lw=0.8, ls="--")
    ang = np.deg2rad(np.linspace(-25 - 24, -25 + 24, 30))
    a.add_patch(Polygon(np.r_[[cam], np.c_[cam[0] + 4.6 * np.cos(ang), cam[1] + 4.6 * np.sin(ang)]], fc="#1f6fb4", alpha=0.08, ec="none"))
    a.plot([cam[0], cam[0] + 3.0 * np.cos(-pitch)], [cam[1], cam[1] - 3.0 * np.sin(pitch)], color="#1f6fb4", lw=1.2)
    a.annotate("", xy=(cam[0] + 1.3, cam[1]), xytext=(cam[0], cam[1]), arrowprops=dict(arrowstyle="-", color="#999", ls=":"))
    a.add_patch(Wedge(cam, 0.9, -25, 0, fc="none", ec="#c0392b", lw=1.2))
    a.text(cam[0] + 1.0, cam[1] - 0.22, "25°", color="#c0392b", fontsize=8)
    arrow(a, (0, 0.02), (0.7, 0.02), C["malo"]); arrow(a, (0, 0.02), (0, 0.7), C["malo"])
    a.text(0.75, 0.05, "x$_B$", color=C["malo"], fontsize=8); a.text(-0.2, 0.7, "z$_B$", color=C["malo"], fontsize=8)
    a.text(-0.9, -0.42, "B: origen en el contacto con el suelo", fontsize=7.5, color=C["malo"])
    a.annotate("", xy=(-1.1, 1.0), xytext=(-1.1, 0.0), arrowprops=dict(arrowstyle="<->", color="#333"))
    a.text(-1.75, 0.45, "1.0 m", fontsize=8)
    a.annotate("", xy=(0.35, 1.45), xytext=(0.0, 1.45), arrowprops=dict(arrowstyle="<->", color="#333"))
    a.text(0.0, 1.5, "0.35 m", fontsize=8)
    a.text(-1.0, 1.75, "S: cámara estéreo (b = 0.25 m)\n/ sensor de profundidad", fontsize=7.5, color="#1f6fb4", ha="left")
    a.plot([2.0, 3.0, 3.8], [-0.0, 0.05, 0.12], "o", color="#e07b00", ms=3)
    a.text(2.3, 0.35, "puntos de referencia\n(rocas, crestas)", fontsize=7.5, color="#e07b00")
    a.text(2.0, 1.55, "$T_{BS}=(R_y(25°),\\,[0.35,0,1.0])$", fontsize=8.5, bbox=dict(fc="white", ec="#aaa", boxstyle="round"))
    a.set_xlim(-1.8, 4.8); a.set_ylim(-0.7, 2.2)
    # (b) vista superior
    b.set_aspect("equal"); b.set_title("(b) Vista superior: incremento $(\\Delta x,\\Delta y,\\Delta\\psi)$ entre cuadros", fontsize=9)
    p0, p1 = np.array([0.0, 0.0]), np.array([1.1, 0.35]); y0, y1 = 0.0, 0.3
    for p, y, col, lab in ((p0, y0, "#888", "k−1"), (p1, y1, "#1a8f4f", "k")):
        d = np.array([np.cos(y), np.sin(y)])
        b.add_patch(Rectangle(p - np.array([0.4, 0.25]), 0.8, 0.5, angle=0, fc="none", ec=col, lw=1.3,
                              transform=matplotlib.transforms.Affine2D().rotate_around(*p, y) + b.transData))
        arrow(b, p, p + 0.6 * d, col)
        b.text(*(p - 0.45 * np.array([-np.sin(y), np.cos(y)]) - 0.15 * d), f"cuadro {lab}", color=col, fontsize=8)
        for sgn in (-1, 1):
            ang = y + sgn * np.deg2rad(33)
            b.plot([p[0], p[0] + 4.2 * np.cos(ang)], [p[1], p[1] + 4.2 * np.sin(ang)], color=col, lw=0.7, ls="--")
    arrow(b, p0, p1, C["malo"], lw=1.6)
    b.text(0.35, 0.42, "Δ", color=C["malo"], fontsize=11)
    rng = np.random.default_rng(3)
    lx, ly = 1.6, 1.0
    for i in range(-1, 5):
        for j in range(-2, 3):
            q = np.array([1.2 + i * lx, j * ly + 0.15 * (i % 2)]) + 0.04 * rng.normal(size=2)
            b.plot(*q, "o", color="#e07b00", ms=4, alpha=0.9)
    b.annotate("", xy=(1.2 + 1.6 + 0.0, 2.35), xytext=(1.2, 2.35), arrowprops=dict(arrowstyle="<->", color="#e07b00"))
    b.text(1.55, 2.5, "periodo 1.6 m\n(mismo aspecto)", fontsize=7.5, color="#e07b00", ha="center")
    b.set_xlim(-0.9, 5.2); b.set_ylim(-2.4, 3.3)
    b.set_xlabel("x [m]"); b.set_ylabel("y [m]")
    savefig(fig, "fig01_modelo_simplificado.png")


# ---------------------------------------------------------------------------------------------- Fig 2: terrenos
def fig02():
    fig, ax = plt.subplots(2, 4, figsize=(11, 5.3), gridspec_kw=dict(height_ratios=[1.0, 0.65]))
    for k, n in enumerate(TERR):
        T = Terrain(make_spec(n), 1)
        a = ax[0, k]
        r = 12.0
        i0 = int((T.half - r) / T.spec.res); i1 = int((T.half + r) / T.spec.res)
        a.imshow(T.H[i0:i1, i0:i1].T, origin="lower", extent=[-r, r, -r, r], cmap="gist_earth", vmin=-0.5, vmax=0.5)
        m = (np.abs(T.xy[:, 0]) < r) & (np.abs(T.xy[:, 1]) < r)
        rep = T.is_rep[m]
        a.plot(T.xy[m][~rep, 0], T.xy[m][~rep, 1], ".", ms=2.5, color="#e07b00")
        a.plot(T.xy[m][rep, 0], T.xy[m][rep, 1], ".", ms=2.5, color="#c0392b")
        a.set_title(f"{TN[n]}  (ρ={T.spec.density:.1f} pts/m², rep={T.spec.rep:.1f})", fontsize=8.5)
        a.set_aspect("equal"); a.grid(False); a.set_xticks([]); a.set_yticks([])
        b = ax[1, k]
        xs = np.linspace(-15, 15, 600)
        b.plot(xs, T.h(xs, np.zeros_like(xs)), color="#6b5b45")
        b.set_ylim(-0.6, 0.8)
        b.set_xlabel("x [m] (y=0)"); b.set_ylabel("altura [m]" if k == 0 else "")
        b.text(0.02, 0.88, f"σ$_h$ = {T.H[i0:i1, i0:i1].std():.2f} m", transform=b.transAxes, fontsize=8)
    fig.text(0.5, 0.995, "Puntos de referencia: naranja = únicos, rojo = copias de una plantilla periódica (aliasing)", ha="center", fontsize=8.5)
    fig.tight_layout()
    savefig(fig, "fig02_terrenos.png")


# ---------------------------------------------------------------------------------------------- Fig 3: asociaciones verdaderas y falsas
def fig03():
    T = Terrain(make_spec("dunas"), 4)
    path = make_path()
    k = 40
    st = Stereo(); r = np.random.default_rng(1)
    obs = []
    for q in (path[k - 1], path[k]):
        Tb, _, _ = body_pose(T, *q); obs.append(st.observe(T, Tb @ T_BS, r))
    op, oc = obs
    from vo.sim import _pred_T
    from vo.sensors import WheelGyro
    d_true = se2_rel(path[k - 1], path[k])
    Tp = _pred_T(d_true * np.array([1.04, 1.04, 1.0]), (0, 0), (0, 0))
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.7), sharex=True, sharey=True)
    prs = [("Sin guía (vecino más próximo + razón)", match_unguided(op["desc"], oc["desc"], ratio=0.8)),
           ("Sin guía, sin razón de Lowe", match_unguided(op["desc"], oc["desc"], ratio=None)),
           ("Guiada por el movimiento previsto", match_guided(op["P"], op["desc"], op["sig"], oc["P"], oc["desc"], oc["sig"], Tp))]
    out = {}
    for a, (tt, pr) in zip(ax, prs):
        a.plot(op["P"][:, 0], op["P"][:, 1], "o", ms=4, color="#888", label="cuadro k−1")
        Qc = oc["P"] @ Tp[:3, :3].T + Tp[:3, 3]
        a.plot(Qc[:, 0], Qc[:, 1], "s", ms=3.5, mfc="none", color=C["vo"], label="cuadro k (con T prevista)")
        good = op["idx"][pr[:, 0]] == oc["idx"][pr[:, 1]] if len(pr) else np.array([], bool)
        for (i, j), g in zip(pr, good):
            a.plot([op["P"][i, 0], Qc[j, 0]], [op["P"][i, 1], Qc[j, 1]], color=C["bueno"] if g else C["malo"], lw=0.9 if g else 1.0, alpha=0.8)
        a.set_title(f"{tt}\n{int(good.sum())} correctas, {int((~good).sum())} falsas", fontsize=8.5)
        a.set_aspect("equal"); a.set_xlabel("x$_S$ [m]")
        out[tt] = [int(good.sum()), int((~good).sum())]
    ax[0].set_ylabel("y$_S$ [m]"); ax[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    savefig(fig, "fig03_asociaciones.png"); save_caso("fig03", out)


# ---------------------------------------------------------------------------------------------- Fig 4: aliasing (E2)
def fig04():
    d = mc()["E2"]
    reps = d["reps"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for key, lab, col in (("guiado", "Guiada", C["bueno"]), ("no_guiado", "Sin guía", C["malo"])):
        for a, (k, tl) in zip(ax, (("prec", "Precisión de asociaciones (inliers)"), ("vo_fail", "Fracción de cuadros sin solución"), ("ate", "ATE RMSE [m]"))):
            m = np.array([d[key][str(r)][k]["mean"] if d[key][str(r)][k] else np.nan for r in reps])
            s = np.array([d[key][str(r)][k]["std"] if d[key][str(r)][k] else np.nan for r in reps])
            a.errorbar(reps, m, s, marker="o", color=col, label=lab, capsize=2)
            a.set_title(tl, fontsize=9); a.set_xlabel("grado de repetición del terreno")
    ax[0].legend(); ax[0].set_ylim(0, 1.05); ax[1].set_ylim(0, 1.0)
    fig.tight_layout(); savefig(fig, "fig04_aliasing.png")


# ---------------------------------------------------------------------------------------------- Fig 5: degeneración ICP
def fig05():
    d = mc()["E3"]
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.5))
    # (a) menor autovalor normalizado por terreno (una corrida de ICP en cada uno)
    ev = {}
    for n in TERR:
        r = run(SimCfg(terrain=n, mode="icp", seed=0, laps=0.6))
        e = r["diag"]["eig_min"]; e = e[np.isfinite(e)]
        ev[n] = e
    pos = np.arange(4)
    bp = ax[0].boxplot([ev[n] for n in TERR], positions=pos, widths=0.55, showfliers=False, patch_artist=True)
    for p in bp["boxes"]:
        p.set_facecolor("#cfe0f1")
    ax[0].set_yscale("log"); ax[0].set_xticks(pos); ax[0].set_xticklabels([TN[n] for n in TERR])
    ax[0].set_title("λ$_{min}$ del Hessiano (t$_x$,t$_y$,θ$_z$) del ICP", fontsize=9)
    save_caso("fig05_eig_mediana", {n: float(np.median(ev[n])) for n in TERR})
    amps = d["amps"]
    for mode in ("icp", "fusion"):
        m = np.array([d["vs_amp"][f"{a}|{mode}"]["ate"]["mean"] for a in amps])
        s = np.array([d["vs_amp"][f"{a}|{mode}"]["ate"]["std"] for a in amps])
        ax[1].errorbar(amps, m, s, marker="o", color=C[mode], label=NAME[mode], capsize=2)
    ax[1].set_xlabel("número de rocas en el área (relieve métrico)"); ax[1].set_title("ATE RMSE según el relieve (regolito)", fontsize=9); ax[1].legend(fontsize=7)
    dens = d["dens"]
    for mode in ("vo", "fusion"):
        m = np.array([d["vs_dens"][f"{x}|{mode}"]["ate"]["mean"] for x in dens])
        s = np.array([d["vs_dens"][f"{x}|{mode}"]["ate"]["std"] for x in dens])
        ax[2].errorbar(dens, m, s, marker="o", color=C[mode], label=NAME[mode], capsize=2)
    ax[2].set_xscale("log"); ax[2].set_xlabel("densidad de puntos de referencia [1/m²]"); ax[2].set_title("ATE RMSE según la textura (regolito)", fontsize=9); ax[2].legend(fontsize=7)
    for a in ax[1:]:
        a.set_ylabel("ATE RMSE [m]")
    fig.tight_layout(); savefig(fig, "fig05_degeneracion.png")


# ---------------------------------------------------------------------------------------------- Fig 6: trayectorias
def fig06():
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.5))
    out = {}
    for a, n in zip(ax, TERR):
        a.plot([], [])
        first = True
        for mode in ("odom", "vo", "fusion"):
            r = run(SimCfg(terrain=n, mode=mode, seed=0))
            if first:
                a.plot(r["truth"][:, 0], r["truth"][:, 1], color=C["verdad"], lw=2.2, label="verdad", alpha=0.5); first = False
            a.plot(r["est"][:, 0], r["est"][:, 1], color=C[mode], lw=1.2, label=NAME[mode])
            out.setdefault(n, {})[mode] = dict(final=r["metrics"]["final"], ate=r["metrics"]["ate"], dist=r["metrics"]["dist"])
        a.set_aspect("equal"); a.set_title(TN[n], fontsize=9.5); a.set_xlabel("x [m]")
    ax[0].set_ylabel("y [m]"); ax[0].legend(fontsize=6.5, loc="lower left")
    fig.tight_layout(); savefig(fig, "fig06_trayectorias.png"); save_caso("fig06", out)


# ---------------------------------------------------------------------------------------------- Fig 7: deriva por terreno y estimador
def fig07():
    d = mc()["E1"]
    modes = ["odom", "vo", "icp", "fusion"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    w = 0.2
    for i, mode in enumerate(modes):
        m = [d[n][mode]["ate"]["mean"] for n in TERR]; s = [d[n][mode]["ate"]["std"] for n in TERR]
        ax[0].bar(np.arange(4) + (i - 1.5) * w, m, w, yerr=s, color=C[mode], label=NAME[mode], capsize=2)
        m = [d[n][mode]["drift_pct"]["mean"] for n in TERR]; s = [d[n][mode]["drift_pct"]["std"] for n in TERR]
        ax[1].bar(np.arange(4) + (i - 1.5) * w, m, w, yerr=s, color=C[mode], capsize=2)
    for a, t in zip(ax, ("ATE RMSE [m]", "Error final / distancia [%]")):
        a.set_xticks(range(4)); a.set_xticklabels([TN[n] for n in TERR]); a.set_title(t, fontsize=9.5)
    ax[0].legend(fontsize=7.5, ncol=4, loc="lower center", bbox_to_anchor=(1.1, 1.08), frameon=False)
    for a_ in ax: a_.set_ylim(bottom=0)
    fig.tight_layout(); savefig(fig, "fig07_deriva.png")


# ---------------------------------------------------------------------------------------------- Fig 8: cierres de lazo
def fig08():
    d = mc()["E4"]
    cfg = SimCfg(terrain="dunas", mode="odom", guided=False, loops=True, path="lazo", seed=1, loop_min_inl=6, overrides=dict(rep=1.0))
    r = run(cfg)
    fig = plt.figure(figsize=(11.5, 6.0))
    gs = fig.add_gridspec(2, 3)
    kt, kf = r["kf_truth"], r["kf_poses"]
    pols = [("sin_cierres", "Sin cierres"), ("ingenuo", "Ingenuo (acepta todo)"), ("compuerta+dcs", "Compuerta χ² + DCS")]
    info = {}
    for q, (p, tl) in enumerate(pols):
        a = fig.add_subplot(gs[0, q])
        s = solve_policy(r, p)
        a.plot(kt[:, 0], kt[:, 1], color=C["verdad"], lw=3, alpha=0.4, label="verdad")
        a.plot(s["poses"][:, 0], s["poses"][:, 1], color=C["fusion"] if p != "ingenuo" else C["malo"], lw=1.3, label="grafo optimizado")
        for ai in s["accepted"]:
            l = r["loops"][ai]
            col = C["bueno"] if l["true"] else C["malo"]
            a.plot([s["poses"][l["i"], 0], s["poses"][l["j"], 0]], [s["poses"][l["i"], 1], s["poses"][l["j"], 1]], color=col, lw=0.6 if l["true"] else 1.4, alpha=0.5 if l["true"] else 1)
        from vo.posegraph import ate
        a.set_title(f"{tl}\nATE {ate(s['poses'], kt):.2f} m · {s['tp']} verd. / {s['fp']} falsos", fontsize=8.5)
        a.set_aspect("equal"); a.set_xlabel("x [m]")
        info[p] = dict(ate=ate(s["poses"], kt), tp=s["tp"], fp=s["fp"])
    save_caso("fig08_ejemplo", info)
    a = fig.add_subplot(gs[1, :2])
    key = "lazo|6"
    names = {"sin_cierres": "sin cierres", "ingenuo": "ingenuo", "compuerta": "compuerta χ²", "dcs": "DCS", "compuerta+dcs": "compuerta+DCS"}
    x = np.arange(len(POLICIES)); wd = 0.35
    for o, (kk, col) in enumerate((("lazo|6", "#1f6fb4"), ("carriles|6", "#e07b00"))):
        m = [d[kk]["pols"][p]["ate_median"] for p in POLICIES]
        q = np.array([d[kk]["pols"][p]["ate_all"] for p in POLICIES])
        a.bar(x + (o - 0.5) * wd, m, wd, color=col, label=("lazo cerrado" if o == 0 else "carriles") + " (mediana)")
        a.plot(np.repeat(x + (o - 0.5) * wd, q.shape[1]), q.ravel(), "k.", ms=3)
    a.set_xticks(x); a.set_xticklabels([names[p] for p in POLICIES]); a.set_yscale("log"); a.set_ylabel("ATE de llaves [m]"); a.legend(fontsize=8)
    a.set_title("Verificación débil (≥6 inliers), terreno 100 % repetitivo: puntos = semillas", fontsize=9)
    a = fig.add_subplot(gs[1, 2])
    labs, tps, fps = [], [], []
    for kk in ("lazo|6", "lazo|12", "carriles|6", "carriles|12"):
        labs.append(kk.replace("|", "\n≥")); tps.append(d[kk]["pols"]["ingenuo"]["tp"]); fps.append(d[kk]["pols"]["ingenuo"]["fp"])
    a.bar(range(4), tps, color=C["bueno"], label="verdaderos"); a.bar(range(4), fps, bottom=tps, color=C["malo"], label="falsos")
    a.set_xticks(range(4)); a.set_xticklabels(labs, fontsize=7.5); a.legend(fontsize=8); a.set_title("Cierres detectados (media/corrida)", fontsize=9)
    fig.tight_layout(); savefig(fig, "fig08_cierres.png")


# ---------------------------------------------------------------------------------------------- Fig 9: consistencia
def fig09():
    d = mc()["E5"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    w = 0.35
    for o, (k, col, lab) in enumerate((("consciente", C["fusion"], "información consciente de la geometría"), ("isotropa", C["malo"], "covarianza isótropa fija"))):
        m = [d[n][k]["nees"]["mean"] for n in TERR]; s = [d[n][k]["nees"]["std"] for n in TERR]
        ax[0].bar(np.arange(4) + (o - 0.5) * w, m, w, yerr=s, color=col, label=lab, capsize=2)
        m = [d[n][k]["ate"]["mean"] for n in TERR]; s = [d[n][k]["ate"]["std"] for n in TERR]
        ax[1].bar(np.arange(4) + (o - 0.5) * w, m, w, yerr=s, color=col, capsize=2)
    ax[0].axhline(3, color="k", ls="--", lw=1); ax[0].text(3.45, 3.3, "ideal = 3", ha="right", fontsize=8)
    ax[0].set_yscale("log"); ax[0].set_title("NEES medio (pose SE(2), 3 gl)", fontsize=9.5); ax[0].legend(fontsize=7)
    ax[1].set_title("ATE RMSE [m]", fontsize=9.5)
    for a in ax:
        a.set_xticks(range(4)); a.set_xticklabels([TN[n] for n in TERR])
    fig.tight_layout(); savefig(fig, "fig09_consistencia.png")


# ---------------------------------------------------------------------------------------------- Fig 10: caso de estudio (mixto) en el tiempo
def fig10():
    fig, ax = plt.subplots(3, 1, figsize=(10, 6.6), sharex=True)
    out = {}
    for mode in ("odom", "icp", "fusion"):
        r = run(SimCfg(terrain="mixto", mode=mode, seed=0))
        e = np.linalg.norm(r["est"][:, :2] - r["truth"][:, :2], axis=1)
        s = np.sqrt(np.maximum(r["P"][:, 0, 0] + r["P"][:, 1, 1], 0))
        k = np.arange(len(e))
        ax[0].plot(k, e, color=C[mode], label=NAME[mode])
        if mode == "fusion":
            ax[0].fill_between(k, 0, 2 * s, color=C[mode], alpha=0.15, label="2σ posición (filtro)")
            vo = r["diag"]["vo_ok"]
            ax[1].plot(k, r["diag"]["n_inl"], color=C["vo"], lw=0.9, label="inliers VO")
            ax[1].set_ylabel("inliers VO"); ax[1].axhline(8, color="k", ls=":", lw=0.8)
            ax[2].plot(k, r["diag"]["eig_min"], color=C["icp"], lw=0.9); ax[2].set_yscale("log"); ax[2].set_ylabel("λ$_{min}$ ICP")
            out = dict(vo_fail=r["metrics"]["vo_fail"], ate=r["metrics"]["ate"], t_ms=r["metrics"]["t_ms"])
    ax[0].set_ylabel("error de posición [m]"); ax[0].legend(fontsize=8, ncol=2)
    ax[2].set_xlabel("cuadro"); ax[0].set_title("Terreno mixto (poca textura y repetitivo): error en el tiempo", fontsize=9.5)
    fig.tight_layout(); savefig(fig, "fig10_caso_mixto.png"); save_caso("fig10", out)


# ---------------------------------------------------------------------------------------------- Fig 11: arquitectura
def fig11():
    fig, ax = plt.subplots(figsize=(11, 4.6)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 4.6)
    box(ax, (0.1, 3.3), (1.8, 0.9), "Cámara estéreo\n(puntos 3D + descriptores)", "#dbe8f5")
    box(ax, (0.1, 1.9), (1.8, 0.9), "Sensor de profundidad\n(nube + normales)", "#dbe8f5")
    box(ax, (0.1, 0.5), (1.8, 0.9), "Ruedas + giróscopo\n(Δ, Σ creída)", "#e5e5e5")
    box(ax, (2.6, 3.3), (2.0, 0.9), "Asociación guiada\n+ RANSAC (Kabsch)", "#e8f3e8")
    box(ax, (2.6, 1.9), (2.0, 0.9), "ICP punto-a-plano\n+ análisis de degeneración", "#fdebd5")
    box(ax, (5.3, 2.6), (2.0, 1.2), "Información → (Δx,Δy,Δψ)\nAd⁻ᵀΛAd⁻¹, Schur, M", "#f3e8f5")
    box(ax, (5.3, 0.9), (2.0, 1.0), "Fusión Λ_f = Λ_w + ΣΛ_i\n+ compuerta χ²", "#e8f3e8", bold=True)
    box(ax, (8.0, 0.9), (2.4, 1.0), "Integración SE(2)\n+ covarianza (P)", "#e8f3e8")
    box(ax, (8.0, 2.6), (2.4, 1.2), "Llaves cada 2 m\n+ cierre de lazo\n(firma, RANSAC)", "#fbe9e7")
    box(ax, (8.0, 4.0), (2.4, 0.5), "Grafo de poses: compuerta χ² + DCS", "#fbe9e7", fs=7.5)
    for p, q in (((1.9, 3.75), (2.6, 3.75)), ((1.9, 2.35), (2.6, 2.35)), ((4.6, 3.75), (5.3, 3.4)), ((4.6, 2.35), (5.3, 2.95)),
                 ((6.3, 2.6), (6.3, 1.9)), ((1.9, 0.95), (5.3, 1.2)), ((7.3, 1.4), (8.0, 1.4)), ((9.2, 1.9), (9.2, 2.6)), ((9.2, 3.8), (9.2, 4.0))):
        arrow(ax, p, q)
    arrow(ax, (3.6, 1.9), (3.6, 1.55), "#999", ls=":"); ax.text(3.7, 1.55, "T₀ (VO o ruedas)", fontsize=7, color="#666")
    arrow(ax, (3.6, 3.3), (3.6, 2.8), "#999", ls=":")
    ax.text(5.5, 0.35, "pose (x, y, ψ) y covarianza P → planificación", fontsize=8.5, color="#1a8f4f")
    savefig(fig, "fig11_arquitectura.png")


FIGS = {1: fig01, 2: fig02, 3: fig03, 4: fig04, 5: fig05, 6: fig06, 7: fig07, 8: fig08, 9: fig09, 10: fig10, 11: fig11}

if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    sel = [int(x) for x in sys.argv[1:]] or list(FIGS)
    for k in sel:
        FIGS[k]()
