"""Genera las figuras del capítulo en ./figuras (PNG, 200 dpi) y las cifras clave en ./figuras/resultados.json.

Uso (desde la raíz del proyecto):
    python scripts/montecarlo.py 20              # (una vez) experimentos Monte Carlo -> figuras/mc.json (~15 min)
    python scripts/generar_figuras.py            # todas las figuras
    python scripts/generar_figuras.py 1 5 7      # solo algunas
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from swarm import make_scenario, Sim, make_policy, Fault, Params
from swarm.allocators import cbba, central_ls
from swarm.planning import route_utility

FIG = os.path.join(ROOT, "figuras")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "savefig.dpi": 200, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})
COLP = {"static": "#C62828", "greedy": "#EF6C00", "cbba": "#1565C0", "central": "#2E7D32"}
NAME = {"static": "Estático", "greedy": "Subasta (SSI)", "cbba": "CBBA", "central": "Central (referencia)"}
STC = ["#ECEFF1", "#90A4AE", "#1565C0", "#FDD835", "#2E7D32", "#6A1B9A", "#E65100", "#212121"]
STN = ["libre", "avanza", "trabaja", "cola", "carga", "relevo", "varado", "muerto"]
KCOL = {"core": "#EF6C00", "spec": "#8E24AA", "img": "#00838F"}
RES = {}


def save(name):
    plt.savefig(os.path.join(FIG, name)); plt.close()


def faults_demo():
    return [Fault(3000, 0, "leak", 40.0), Fault(4500, 2, "drill"), Fault(5200, 7, "fade", 0.2), Fault(6000, 5, "radio")]


def run_demo(pol, record=True):
    s = Sim(make_scenario(3), make_policy(pol), faults_demo(), record=record)
    r = s.run()
    return s, r


def draw_world(ax, sc, dark=False, alpha=1.0):
    w = sc["world"]
    f = np.where(np.isfinite(w.factor), w.factor, np.nan).T
    cmap = plt.get_cmap("YlOrBr" if not dark else "copper")
    ax.imshow(np.where(np.isnan(f), np.nan, f), origin="lower", extent=(0, w.nx * w.cs, 0, w.ny * w.cs), cmap=cmap, vmin=0.8, vmax=4.0, alpha=0.35 * alpha)
    ob = np.isnan(f)
    ax.imshow(np.where(ob, 1.0, np.nan), origin="lower", extent=(0, w.nx * w.cs, 0, w.ny * w.cs), cmap="Greys", vmin=0, vmax=2, alpha=0.75)
    ax.set_xlim(0, w.nx * w.cs); ax.set_ylim(0, w.ny * w.cs); ax.set_aspect("equal")


def draw_tasks(ax, sc, tasks=None, size=34, done=None):
    for t in (tasks or sc["tasks"]):
        if t.kind != "sample":
            continue
        k = t.id.rstrip("0123456789")
        mk = {"core": "o", "spec": "^", "img": "s"}[k]
        ax.scatter(*t.pos, marker=mk, s=size, c=KCOL[k], edgecolors="k", linewidths=0.4, zorder=5, alpha=0.4 if (done and t.id in done) else 1)
        if t.link_required:
            ax.scatter(*t.pos, marker="o", s=size * 2.6, facecolors="none", edgecolors="#C62828", linewidths=0.7, zorder=4)


# ---------------------------------------------------------------------------------------------------
def fig1():
    """Modelo simplificado del sistema (estilo esquema con etiquetas)."""
    sc = make_scenario(3)
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    bg = "#1E2127"
    fig.patch.set_facecolor(bg); ax.set_facecolor(bg)
    w = sc["world"]
    f = np.where(np.isfinite(w.factor), w.factor, np.nan).T
    ax.imshow(np.where(np.isnan(f), np.nan, f), origin="lower", extent=(0, 600, 0, 400), cmap="bone", vmin=0.2, vmax=3.2, alpha=0.9)
    ax.imshow(np.where(np.isnan(f), 1.0, np.nan), origin="lower", extent=(0, 600, 0, 400), cmap="gray", vmin=0, vmax=1.6, alpha=0.9)
    for xg in range(0, 601, 100):
        ax.axvline(xg, color="white", lw=0.2, alpha=0.15)
    for yg in range(0, 401, 100):
        ax.axhline(yg, color="white", lw=0.2, alpha=0.15)
    P = sc["params"]
    base = np.array(sc["base"]); posts = [np.array(p) for p in sc["posts"]]
    chain = [base] + posts
    for p in chain:
        ax.add_patch(Circle(p, P.comm_range, fill=False, ls="--", lw=0.7, ec="#80DEEA", alpha=0.55))
    for a, b in zip(chain[:-1], chain[1:]):
        ax.plot(*zip(a, b), color="#80DEEA", lw=1.6, alpha=0.9, zorder=3)
    for t in sc["tasks"]:
        if t.kind == "sample":
            k = t.id.rstrip("0123456789")
            ax.scatter(*t.pos, marker={"core": "o", "spec": "^", "img": "s"}[k], s=42, c=KCOL[k], edgecolors="white", linewidths=0.5, zorder=5)
            if t.link_required:
                ax.scatter(*t.pos, marker="o", s=120, facecolors="none", edgecolors="#FF8A80", linewidths=0.8, zorder=4)
    for i, p in enumerate(posts):
        ax.scatter(*p, marker="D", s=95, c="#69F0AE", edgecolors="white", linewidths=0.8, zorder=6)
    ax.scatter(*base, marker="s", s=170, c="#448AFF", edgecolors="white", linewidths=1, zorder=6)
    rng = np.random.default_rng(2)
    for r in sc["robots"]:
        ax.scatter(r["x"], r["y"], marker="o", s=32, c="#FFEB3B", edgecolors="k", linewidths=0.6, zorder=7)
    kw = dict(color="white", fontsize=8.3, arrowprops=dict(arrowstyle="-", color="#CFD8DC", lw=0.8), zorder=9, annotation_clip=False)
    t_core = next(t for t in sc["tasks"] if t.id.startswith("core") and t.link_required)
    t_spec = min((t for t in sc["tasks"] if t.id.startswith("spec") and not t.link_required), key=lambda t: t.pos[0])
    t_img = min((t for t in sc["tasks"] if t.id.startswith("img") and not t.link_required), key=lambda t: t.pos[1])
    rock = next(((i + .5) * 10, (j + .5) * 10) for i in range(40, 60) for j in range(28, 40) if not np.isfinite(w.factor[i, j]))
    far = max((t for t in sc["tasks"] if t.link_required), key=lambda t: t.pos[0])
    top, bot = 420, -22
    kw["fontsize"] = 7.6
    ax.annotate("Base: módulo de\naterrizaje y cargador\n(3 plazas)", base, (0, top), ha="left", va="bottom", **kw)
    ax.annotate("Alcance de radio\n140 m: la cadena\nbase–relevos enlaza", (base[0] + 100, base[1] + 98), (135, top), ha="left", va="bottom", **kw)
    ax.annotate("Muestra «espectro»\n(espectrómetro)", t_spec.pos, (270, top), ha="left", va="bottom", **kw)
    ax.annotate("Muestra «núcleo»\n(taladro +\nespectrómetro)", t_core.pos, (395, top), ha="left", va="bottom", **kw)
    ax.annotate("Roca / cráter\n(obstáculo)", rock, (520, top), ha="left", va="bottom", **kw)
    ax.annotate("Robots del enjambre:\nmovilidad, radio, sensores\nvariables y batería", (sc["robots"][0]["x"], sc["robots"][0]["y"] - 4), (0, bot), ha="left", va="top", **kw)
    ax.annotate("Puesto de relevo de\nseñal (robot con radio,\nfijo en su puesto)", posts[0], (170, bot), ha="left", va="top", **kw)
    ax.annotate("Muestra «imagen»\n(cámara)", t_img.pos, (335, bot), ha="left", va="top", **kw)
    ax.annotate("Aro rojo: la muestra\nexige enlace con la base", far.pos, (485, bot), ha="left", va="top", **kw)
    ax.set_xlim(0, 600); ax.set_ylim(0, 400); ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-5, 645); ax.set_ylim(-70, 470)
    save("fig01_modelo_simplificado.png")


def fig2():
    """Protocolo de reasignación ante un fallo."""
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 48)
    def box(x, y, w, h, txt, fc, ec="#37474F", fs=8.4, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=1.0))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, weight="bold" if bold else None)
    def arr(a, b, txt=None, rad=0.0, dy=1.6):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.1, color="#37474F", connectionstyle=f"arc3,rad={rad}"))
        if txt:
            ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, txt, ha="center", fontsize=7.4, color="#455A64", style="italic")
    box(1, 33, 17, 11, "FALLO\nsensor · batería\n· radio", "#FFCDD2", bold=True)
    box(22, 33, 24, 11, "DETECCIÓN\nautodiagnóstico (30 s)\nsilencio de latido (120 s)", "#FFE0B2")
    box(50, 33, 20, 11, "ACTUALIZAR\ncapacidades y energía\nconocidas del robot", "#FFF9C4")
    box(74, 33, 25, 11, "LIBERAR\ntareas que ya no puede hacer\n(muestras, relevo, recarga)", "#DCEDC8")
    box(2, 13, 24, 13, "REASIGNAR\nSSI · CBBA · central\nutilidad = valor·descuento\n− energía, con recarga", "#BBDEFB", bold=True)
    box(31, 13, 22, 13, "TRANSICIONES SEGURAS\nrelevo «primero conectar»\nrescate de varados\nrecarga con reserva", "#E1BEE7")
    box(58, 13, 20, 13, "EJECUTAR\nruta + decisión local\n(reserva, estrés)", "#C8E6C9")
    box(82, 13, 16, 13, "MONITORIZAR\nreplan. periódica\n(10 min) y por eventos", "#CFD8DC")
    arr((18.4, 38.5), (21.6, 38.5)); arr((46.4, 38.5), (49.6, 38.5)); arr((70.4, 38.5), (73.6, 38.5))
    arr((84, 32.6), (14, 26.6), rad=-0.12)
    arr((26.4, 19.5), (30.6, 19.5)); arr((53.4, 19.5), (57.6, 19.5)); arr((78.4, 19.5), (81.6, 19.5))
    arr((90, 12.6), (12, 8.0), None); ax.plot([90, 90, 12, 12], [12.6, 6, 6, 12.6], color="#37474F", lw=1.1)
    ax.text(51, 4.0, "nuevo fallo, tarea nueva o rescate  →  vuelve a REASIGNAR", ha="center", fontsize=7.6, color="#455A64", style="italic")
    ax.text(50, 1.0, "retraso de recuperación = detección + espera de la siguiente replanificación + tiempo de consenso", ha="center", fontsize=7.8)
    save("fig02_protocolo_reasignacion.png")


def fig3():
    """Perfil de energía y actividad de varios robots (misión sin fallos, CBBA)."""
    s = Sim(make_scenario(3), make_policy("cbba"), [], record=True)
    r = s.run()
    h = r.hist; t = h["t"] / 3600
    E = h["rob"][:, :, 2]; st = h["rob"][:, :, 3]
    sel = [0, 3, 5, 7]
    fig, axs = plt.subplots(len(sel), 1, figsize=(9, 5.6), sharex=True, gridspec_kw=dict(hspace=0.25))
    for ax, i in zip(axs, sel):
        ax.plot(t, E[:, i], color="#263238", lw=1.2)
        ax.axhline(s.P.reserve * s.P.E_max, color="#C62828", ls="--", lw=0.8)
        for c in range(8):
            m = st[:, i] == c
            if m.any():
                ax.fill_between(t, 0, 175, where=m, color=STC[c], alpha=0.35, step="post", lw=0)
        ax.set_ylim(0, 170); ax.set_ylabel(f"R{i}  E [Wh]")
        ax.text(0.995, 0.82, ",".join(sorted(x for x in s.robots[i].caps if x not in ("mobility", "radio"))) or "sin sensores", transform=ax.transAxes, ha="right", fontsize=7.5)
    axs[-1].set_xlabel("tiempo [h]"); axs[-1].set_xlim(0, 4)
    from matplotlib.patches import Patch
    axs[0].legend(handles=[Patch(color=STC[c], alpha=0.5, label=STN[c]) for c in (0, 1, 2, 4, 5)] + [plt.Line2D([], [], color="#C62828", ls="--", label="reserva")],
                  ncol=6, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False)
    save("fig03_energia_actividad.png")


def fig4():
    """Escala de CBBA: rondas y mensajes frente a N y a la topología; calidad frente a la central."""
    out = {}
    Ns = [4, 8, 12, 16, 24]
    topo = ["completo", "anillo", "línea"]
    rows = {t: dict(rounds=[], msgs=[], q=[], dup=[], cap=[]) for t in topo}
    for N in Ns:
        sc = make_scenario(5, n_robots=N, n_sample=int(4.5 * N))
        s = Sim(sc, make_policy("central"), [])
        ag = [s.snapshot(r, 0.0) for r in s.robots]
        ids = [a["id"] for a in ag]
        T = list(s.tasks.values())
        uc = sum(max(route_utility(s.ctx, a, central_ls(s.ctx, ag, T)[0][a["id"]]), 0) for a in ag) if N <= 16 else None
        for tp in topo:
            if tp == "completo":
                adj = {i: set(ids) - {i} for i in ids}
            elif tp == "anillo":
                adj = {i: {ids[(k - 1) % N], ids[(k + 1) % N]} for k, i in enumerate(ids)}
            else:
                adj = {i: {ids[j] for j in (k - 1, k + 1) if 0 <= j < N} for k, i in enumerate(ids)}
            R, m, rd = cbba(s.ctx, ag, T, adj)
            allt = [x for r in R.values() for x in r]
            dup = len(allt) - len(set(allt))
            seen_ = set(); Rc = {}
            for i in ids:                                  # se cuenta cada tarea una sola vez (primer robot que la tiene)
                Rc[i] = [x for x in R[i] if not (x in seen_ or seen_.add(x))]
            ub = sum(max(route_utility(s.ctx, a, Rc[a["id"]]), 0) for a in ag)
            rows[tp]["dup"].append(dup); rows[tp]["cap"].append(bool(rd >= 80 and not cbba.info["converged"] and not cbba.info["cycled"]))
            rows[tp]["rounds"].append(rd); rows[tp]["msgs"].append(m)
            rows[tp]["q"].append(ub / uc if uc else np.nan)
        print("  N", N, flush=True)
    # tamaño del paquete: calidad frente a la central (N = 8, grafo completo)
    sc = make_scenario(0)
    s0 = Sim(sc, make_policy("central"), [])
    ag = [s0.snapshot(r, 0.0) for r in s0.robots]
    ids = [a["id"] for a in ag]
    T0 = list(s0.tasks.values())
    uc = sum(max(route_utility(s0.ctx, a, central_ls(s0.ctx, ag, T0)[0][a["id"]]), 0) for a in ag)
    bund = {}
    for b in (2, 3, 4, 6, 8, 12):
        R, m, rd = cbba(s0.ctx, ag, T0, {i: set(ids) - {i} for i in ids}, bundle_max=b)
        bund[b] = dict(q=sum(max(route_utility(s0.ctx, a, R[a["id"]]), 0) for a in ag) / uc, rounds=rd, msgs=m)
    RES["bundle"] = bund
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
    for tp, c in zip(topo, ("#1565C0", "#EF6C00", "#6A1B9A")):
        axs[0].plot(Ns, rows[tp]["rounds"], "o-", color=c, label=tp)
        axs[1].plot(Ns, rows[tp]["msgs"], "o-", color=c, label=tp)
        axs[2].plot(Ns[:4], rows[tp]["q"][:4], "o-", color=c, label=tp)
    axs[0].set_title("(a) rondas hasta consenso, ciclo o tope (80)"); axs[1].set_title("(b) mensajes enviados"); axs[1].set_yscale("log")
    axs[2].set_title("(c) utilidad frente a la central"); axs[2].set_ylim(0.6, 1.05)
    for a in axs:
        a.set_xlabel("robots N"); a.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    plt.tight_layout(); save("fig09_cbba_escala.png")
    RES["fig4"] = dict(N=Ns, **{tp: rows[tp] for tp in topo})


def fig5():
    """Diagramas de actividad con fallos: estático frente a CBBA."""
    runs = {p: run_demo(p) for p in ("static", "greedy", "cbba", "central")}
    fig, axs = plt.subplots(2, 1, figsize=(9.4, 5.2), sharex=True, gridspec_kw=dict(hspace=0.22))
    for ax, p in zip(axs, ("static", "cbba")):
        s, r = runs[p]
        h = r.hist; t = h["t"] / 3600; st = h["rob"][:, :, 3]
        for i in range(8):
            for c in range(8):
                m = st[:, i] == c
                if m.any():
                    ax.fill_between(t, i - 0.4, i + 0.4, where=m, color=STC[c], step="post", lw=0)
        for (tf, i, kind) in h["faults"]:
            ax.plot([tf / 3600] * 2, [i - 0.5, i + 0.5], color="#D50000", lw=2.2)
            ax.text(tf / 3600 + 0.02, i - 0.05, {"leak": "fuga", "drill": "taladro", "fade": "batería", "radio": "radio"}[kind], fontsize=7, color="#B71C1C", va="center", bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
        ax.set_yticks(range(8)); ax.set_yticklabels([f"R{i}" for i in range(8)]); ax.invert_yaxis(); ax.set_ylim(7.6, -0.9)
        ax.set_title(f"{NAME[p]}: valor {r.value:.0f} · muestras {r.done['sample']} · puestos de relevo activos {np.mean(r.relay_uptime) * 100:.0f} % del tiempo", loc="left", fontsize=9)
    axs[1].set_xlabel("tiempo [h]"); axs[1].set_xlim(0, 4)
    from matplotlib.patches import Patch
    axs[1].legend(handles=[Patch(color=STC[c], label=STN[c]) for c in range(7)], ncol=7, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)
    save("fig04_actividad_con_fallos.png")
    RES["fig5"] = {p: dict(value=runs[p][1].value, done=runs[p][1].done, uptime=runs[p][1].relay_uptime, rescued=runs[p][1].rescued,
                          stranded=runs[p][1].stranded, link_late=runs[p][1].link_late, recovery=runs[p][1].recovery, msgs=runs[p][1].msgs,
                          churn=runs[p][1].churn) for p in runs}


def fig6():
    """Mapa de rutas antes y después de la pérdida del taladro del robot 2 (CBBA)."""
    sc = make_scenario(3)
    s = Sim(sc, make_policy("cbba"), faults_demo())
    snaps = {}
    while s.t < sc["T"]:
        if abs(s.t - 4470) < 1:
            snaps["antes"] = {r.id: ([r.cur] if isinstance(r.cur, str) else []) + list(r.route) for r in s.robots}
        s.step()
        if abs(s.t - 4830) < 1:
            snaps["despues"] = {r.id: ([r.cur] if isinstance(r.cur, str) else []) + list(r.route) for r in s.robots}
            posn = {r.id: (r.x, r.y) for r in s.robots}
        if s.t > 4900:
            break
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
    cols = plt.get_cmap("tab10")
    for ax, key, ttl in zip(axs, ("antes", "despues"), ("(a) 30 s antes del fallo (taladro de R2)", "(b) tras la reasignación (t = 4830 s)")):
        draw_world(ax, sc)
        for t in sc["tasks"]:
            if t.kind == "relay":
                ax.scatter(*t.pos, marker="D", s=40, c="#2E7D32", edgecolors="k", linewidths=0.4, zorder=6)
        draw_tasks(ax, sc, size=26)
        ax.scatter(*sc["base"], marker="s", s=70, c="#1565C0", zorder=6)
        for i, rt in snaps[key].items():
            pts = [(sc["robots"][i]["x"], sc["robots"][i]["y"]) if key == "antes" else posn[i]] + [sc["tasks"][[t.id for t in sc["tasks"]].index(x)].pos for x in rt if not x.startswith("rescue")]
            if len(pts) > 1:
                P = np.array(pts)
                ax.plot(P[:, 0], P[:, 1], "-", color=cols(i), lw=2.2 if i == 2 else 1.1, alpha=0.95 if i == 2 else 0.7, zorder=3)
            ax.text(pts[0][0] + 6, pts[0][1] + 6, f"R{i}", fontsize=7, color=cols(i), weight="bold", zorder=8)
        ax.set_title(ttl, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(); save("fig05_mapa_reasignacion.png")


def mc():
    p = os.path.join(FIG, "mc.json")
    if not os.path.exists(p):
        raise SystemExit("Falta figuras/mc.json: ejecuta antes scripts/montecarlo.py")
    return json.load(open(p))


def agg(rows, key, **flt):
    v = [r[key] for r in rows if all(r[k] == x for k, x in flt.items())]
    return np.array(v, float)


def ci(v):
    return 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0


def fig7():
    M = mc()["main"]
    ks = sorted({r["k"] for r in M})
    ref = {r["seed"]: r["value"] for r in M if r["pol"] == "central" and r["k"] == 0}
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    out = {}
    for p in ("static", "greedy", "cbba", "central"):
        mu, e = [], []
        for k in ks:
            v = np.array([r["value"] / ref[r["seed"]] for r in M if r["pol"] == p and r["k"] == k]) * 100
            mu.append(v.mean()); e.append(ci(v))
        ax.errorbar(np.array(ks) + (list(COLP).index(p) - 1.5) * 0.06, mu, yerr=e, marker="o", ms=4, capsize=3, color=COLP[p], label=NAME[p], lw=1.4)
        out[p] = dict(mean=mu, ci=e)
    paired = {}
    for p in ("greedy", "cbba", "central"):
        paired[p] = []
        for k in ks:
            d = np.array([(r["value"] - next(q["value"] for q in M if q["seed"] == r["seed"] and q["k"] == k and q["pol"] == "static")) / ref[r["seed"]] * 100
                          for r in M if r["pol"] == p and r["k"] == k])
            paired[p].append((d.mean(), ci(d)))
    out["paired_vs_static"] = paired
    ax.set_xlabel("número de robots con fallo (de 8)"); ax.set_ylabel("valor de ciencia [% de la referencia sin fallos]")
    ax.set_xticks(ks); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    save("fig06_valor_vs_fallos.png"); RES["fig7"] = dict(k=ks, **out, S=mc()["S"])


def fig8():
    M = mc()["main"]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6))
    pols = ("static", "greedy", "cbba", "central")
    unrec = []
    for p in pols:
        n = sum(r["nfault"] for r in M if r["pol"] == p and r["k"] > 0)
        u = sum(r["unrec"] for r in M if r["pol"] == p and r["k"] > 0)
        unrec.append(100 * u / n)
    axs[0].bar([NAME[p] for p in pols], unrec, color=[COLP[p] for p in pols])
    for i, v in enumerate(unrec):
        axs[0].text(i, v + 0.8, f"{v:.0f} %", ha="center", fontsize=8)
    axs[0].set_ylabel("fallos sin recuperar [%]"); axs[0].set_title("(a) tareas afectadas sin reasignar al final", fontsize=9)
    axs[0].tick_params(axis="x", labelsize=7.5)
    kinds = ["drill", "spectro", "camera", "radio", "fade", "leak"]
    lab = {"drill": "taladro", "spectro": "espectr.", "camera": "cámara", "radio": "radio", "fade": "capac.", "leak": "fuga"}
    wdt = 0.2
    med = {}
    for j, p in enumerate(("greedy", "cbba", "central")):
        vals = []
        for kd in kinds:
            v = [tt for r in M if r["pol"] == p and r["k"] > 0 for (kk, tt, nn) in r["recs"] if kk == kd and tt is not None and nn > 0]
            vals.append(np.median(v) / 60 if v else np.nan)
        med[p] = vals
        axs[1].bar(np.arange(len(kinds)) + (j - 1) * wdt * 1.1, vals, wdt, color=COLP[p], label=NAME[p])
    axs[1].set_xticks(range(len(kinds))); axs[1].set_xticklabels([lab[k] for k in kinds], fontsize=8)
    axs[1].set_ylabel("mediana del tiempo de recuperación [min]"); axs[1].set_title("(b) por tipo de fallo (solo fallos con tareas afectadas y recuperados)", fontsize=8.5); axs[1].legend(fontsize=7.5)
    plt.tight_layout(); save("fig07_recuperacion.png")
    RES["fig8"] = dict(unrecovered_pct=dict(zip(pols, unrec)), median_min={p: dict(zip(kinds, v)) for p, v in med.items()})


def fig9():
    M = mc()["main"]
    ks = sorted({r["k"] for r in M})
    fig, axs = plt.subplots(1, 3, figsize=(10.4, 3.2))
    out = {}
    for p in ("static", "greedy", "cbba", "central"):
        for ax, key, sc_ in zip(axs, ("uptime", "link_late", "churn"), (100, 1, 1)):
            mu = [agg(M, key, pol=p, k=k).mean() * sc_ for k in ks]
            ax.plot(ks, mu, "o-", color=COLP[p], label=NAME[p], lw=1.4, ms=4)
            out.setdefault(key, {})[p] = mu
    axs[0].set_title("(a) disponibilidad media de la cadena de relevo [%]", fontsize=8.5)
    axs[1].set_title("(b) muestras entregadas sin enlace", fontsize=8.5)
    axs[2].set_title("(c) cambios de plan (tareas que cambian de robot)", fontsize=8.5)
    for a in axs:
        a.set_xlabel("robots con fallo"); a.set_xticks(ks); a.grid(alpha=0.3)
    axs[0].legend(fontsize=7)
    plt.tight_layout(); save("fig08_relevo_enlace.png"); RES["fig9"] = out


def fig10():
    D = mc()
    ref = {}
    fig, axs = plt.subplots(1, 3, figsize=(10.4, 3.2))
    # (a) retraso de detección
    det = D["detect"]
    ds = sorted({r["detect_scale"] for r in det})
    base = {r["seed"]: r["value"] for r in D["main"] if r["pol"] == "central" and r["k"] == 0}
    out = {}
    for p in ("static", "cbba", "central"):
        mu = [np.mean([r["value"] / base[r["seed"]] * 100 for r in det if r["pol"] == p and r["detect_scale"] == d]) for d in ds]
        axs[0].plot(np.array(ds) * 30, mu, "o-", color=COLP[p], label=NAME[p], ms=4)
        out.setdefault("detect_value", {})[p] = mu
    axs[0].set_xlabel("retraso de detección de sensor/batería [s]"); axs[0].set_ylabel("valor [% ref.]"); axs[0].set_title("(a) retraso de detección (k = 4)", fontsize=8.5)
    rc = sorted({r["comm_range"] for r in D["comm"]})
    for p in ("greedy", "cbba", "central"):
        mu = [np.mean([r["value"] / base[r["seed"]] * 100 for r in D["comm"] if r["pol"] == p and r["comm_range"] == R]) for R in rc]
        axs[1].plot(rc, mu, "o-", color=COLP[p], label=NAME[p], ms=4)
        out.setdefault("comm_value", {})[p] = mu
    axs[1].set_xlabel("alcance de radio [m]"); axs[1].set_title("(b) alcance de comunicaciones (k = 4)", fontsize=8.5)
    for p in ("greedy", "cbba"):
        mu = [np.mean([r["msgs"] for r in D["comm"] if r["pol"] == p and r["comm_range"] == R]) for R in rc]
        axs[2].plot(rc, mu, "o-", color=COLP[p], label=NAME[p], ms=4)
        out.setdefault("comm_msgs", {})[p] = mu
    axs[2].set_yscale("log"); axs[2].set_xlabel("alcance de radio [m]"); axs[2].set_title("(c) mensajes por misión", fontsize=8.5)
    for a in axs:
        a.grid(alpha=0.3)
    axs[0].legend(fontsize=7.5); axs[1].legend(fontsize=7.5)
    plt.tight_layout(); save("fig10_sensibilidad.png"); RES["fig10"] = dict(ds=[d * 30 for d in ds], rc=rc, **out)


def fig11():
    M = mc()["main"]
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ref = {r["seed"]: r["value"] for r in M if r["pol"] == "central" and r["k"] == 0}
    out = {}
    for p in ("static", "greedy", "cbba", "central"):
        sub = [r for r in M if r["pol"] == p and r["k"] == 4]
        x = np.mean([r["msgs"] for r in sub]); y = np.mean([r["value"] / ref[r["seed"]] * 100 for r in sub])
        ax.scatter(x, y, s=70, color=COLP[p], zorder=5); ax.annotate(NAME[p], (x, y), (6, 6), textcoords="offset points", fontsize=8)
        out[p] = dict(msgs=x, value=y, churn=np.mean([r["churn"] for r in sub]))
    ax.set_xscale("log"); ax.set_xlabel("mensajes por misión (k = 4)"); ax.set_ylabel("valor [% de la referencia sin fallos]"); ax.set_ylim(75, 100); ax.grid(alpha=0.3)
    save("fig11_coste_comunicacion.png"); RES["fig11"] = out


def fig12():
    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 46)
    def box(x, y, w, h, t, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=fc, ec="#37474F", lw=1))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
    def arr(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, lw=1, color="#37474F"))
    box(36, 36, 28, 8, "scripts/\nmontecarlo.py · generar_figuras.py", "#ECEFF1")
    box(36, 24, 28, 9, "sim.py\nSim: bucle, fallos, energía,\nradio, relevos, cargadores", "#BBDEFB")
    box(2, 24, 26, 9, "scenario.py · world.py\nterreno, tareas, robots, fallos", "#DCEDC8")
    box(72, 24, 26, 9, "policies.py\nstatic · greedy · cbba · central", "#FFE0B2")
    box(36, 10, 28, 9, "planning.py\neval_route · inserción · prune\n(energía + recarga automática)", "#E1BEE7")
    box(72, 10, 26, 9, "allocators.py\ngreedy_auction · central_ls · cbba", "#FFCDD2")
    box(2, 10, 26, 9, "models.py\nParams · Robot · Task · Fault", "#FFF9C4")
    box(36, 0.5, 28, 6.5, "tests/test_swarm.py (18 pruebas)", "#CFD8DC")
    for a, b in [((50, 36), (50, 33)), ((28, 28.5), (36, 28.5)), ((64, 28.5), (72, 28.5)), ((85, 24), (85, 19)), ((72, 14.5), (64, 14.5)), ((50, 24), (50, 19)), ((28, 14.5), (36, 14.5)), ((50, 10), (50, 7))]:
        arr(a, b)
    save("fig12_arquitectura_codigo.png")


if __name__ == "__main__":
    which = [int(a) for a in sys.argv[1:]] or list(range(1, 13))
    for n in which:
        print("figura", n, flush=True)
        globals()[f"fig{n}"]()
    p = os.path.join(FIG, "resultados.json")
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update(RES)
    def _clean(o):                          # JSON válido: NaN -> null
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        if hasattr(o, "item"):
            o = o.item()
        return None if isinstance(o, float) and o != o else o
    json.dump(_clean(old), open(p, "w"), indent=1)
