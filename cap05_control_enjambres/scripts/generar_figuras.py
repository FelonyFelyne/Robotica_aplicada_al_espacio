"""Genera las figuras del capítulo en ./figuras (PNG, 200 dpi).   Uso:  python scripts/generar_figuras.py"""
import os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from swarm import graphs as G
from swarm.consensus import run_consensus, disagreement, contraction_factor
from swarm.coverage import make_grid, density_gauss, coverage_cost, lloyd_step, voronoi_labels
from swarm.allocation import hungarian
from swarm.transport import grasp_matrix, required_force
from swarm.mission import SITES, WEIGHTS, scenario
from swarm.agent import AgentParams
import metricas

OUT = os.path.join(os.path.dirname(HERE), "figuras"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "savefig.dpi": 200, "savefig.bbox": "tight"})
COL = ["#1565C0", "#2E7D32", "#EF6C00", "#6A1B9A", "#C62828", "#00838F", "#827717", "#4E342E", "#37474F"]
P = AgentParams()


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("  ->", name)


t0 = time.time(); M = metricas.calcular(); print("métricas calculadas en %.0f s" % (time.time() - t0))
Q, dA, phi, X0 = scenario()
side = 30.0

# ---- Fig. 1: escenario --------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.0, 5.2))
n = 60; Z = phi.reshape(n, n)
ax.imshow(Z, origin="lower", extent=[0, side, 0, side], cmap="YlOrBr", alpha=0.8)
ax.scatter(SITES[:, 0], SITES[:, 1], marker="*", s=170, color="#C62828", ec="k", zorder=5, label="sitios de perforación (se revelan al explorar)")
ax.scatter(X0[:, 0], X0[:, 1], s=40, color="#1565C0", ec="k", zorder=5, label="9 robots RT-3 al llegar (módulo de aterrizaje)")
ax.add_patch(Rectangle((0, 0), 8, 8, fill=False, ec="#37474F", ls="--")); ax.text(0.4, 8.4, "zona de despliegue", fontsize=8, color="#37474F")
ax.set_xlim(0, side); ax.set_ylim(0, side); ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
ax.set_title("Zona de trabajo de 30 × 30 m y densidad de interés (exploración)"); ax.legend(loc="upper right", fontsize=7.5)
save(fig, "fig01_escenario.png")

# ---- Fig. 2: abstracción del agente -------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.2))
ax = axs[0]; ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-3.2, 3.8); ax.set_ylim(-2.3, 2.6)
ang = np.deg2rad([0, 120, 240]); V = 0.46 * np.column_stack([np.cos(ang), np.sin(ang)]); F = 1.0 * np.column_stack([np.cos(ang), np.sin(ang)])
ax.add_patch(Circle((0, 0), P.footprint, fc="#E3F2FD", ec="#1565C0", ls="--", lw=1.3))
ax.fill(V[:, 0], V[:, 1], color="#455A64")
for v, f in zip(V, F):
    ax.plot([v[0], f[0]], [v[1], f[1]], color="#9E9E9E", lw=3); ax.scatter(*f, marker="s", color="#C62828", s=40, zorder=5)
ax.add_patch(FancyArrowPatch((0, 0), (P.step * 4, 0), arrowstyle="-|>", mutation_scale=12, color="#2E7D32", lw=2))
ax.text(1.35, 0.18, "paso = 0,30 m\npor ciclo (15 s)", fontsize=8, color="#2E7D32")
ax.text(0, -P.footprint - 0.35, f"huella: círculo de {P.footprint:.1f} m de radio", ha="center", fontsize=8, color="#1565C0")
ax.text(0, 2.35, "agente = punto + huella + paso acotado", ha="center", fontsize=9)
ax.set_title("(a) Del RT-3 al agente")
ax = axs[1]
rng = np.random.default_rng(2); Xg = rng.uniform(0, 20, (10, 2)); Ag = G.adjacency_disc(Xg, 8.0)
for i in range(10):
    for j in range(i + 1, 10):
        if Ag[i, j]: ax.plot(*zip(Xg[i], Xg[j]), color="#90A4AE", lw=1)
ax.scatter(Xg[:, 0], Xg[:, 1], color=COL[0], s=45, zorder=5, ec="k"); ax.add_patch(Circle(Xg[0], 8.0, fill=False, ec="#EF6C00", ls="--"))
ax.text(Xg[0, 0] + 0.4, Xg[0, 1] - 1.3, "alcance de radio $R_c$", color="#E65100", fontsize=8)
ax.set_aspect("equal"); ax.set_xlim(-9, 29); ax.set_ylim(-9, 29); ax.set_title(f"(b) Grafo de comunicación (disco)  $\\lambda_2$ = {G.lambda2(Ag):.2f}")
ax.set_xticks([]); ax.set_yticks([])
ax = axs[2]; ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 8)
nodes = {"tránsito": (2.0, 6.0), "anclado": (8.0, 6.0), "trabajo": (8.0, 1.8), "fallo": (2.0, 1.8)}
colr = {"tránsito": "#E3F2FD", "anclado": "#E8F5E9", "trabajo": "#FFF3E0", "fallo": "#FFEBEE"}
for k, (x, y) in nodes.items():
    ax.add_patch(FancyBboxPatch((x - 1.3, y - 0.6), 2.6, 1.2, boxstyle="round,pad=0.05", fc=colr[k], ec="#37474F")); ax.text(x, y, k, ha="center", va="center", weight="bold")
for a_, b_, lab in [("tránsito", "anclado", "llega al sitio"), ("anclado", "trabajo", "cierra 3 garras"), ("anclado", "tránsito", "nueva tarea")]:
    (x0, y0), (x1, y1) = nodes[a_], nodes[b_]
    off = 0.25 if lab == "nueva tarea" else 0.0
    ax.annotate("", xy=(x1 - 1.3 * np.sign(x1 - x0), y1 + off), xytext=(x0 + 1.3 * np.sign(x1 - x0), y0 + off), arrowprops=dict(arrowstyle="->", color="#37474F"))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2 + off + (0.5 if off == 0 else -0.55), lab, ha="center", fontsize=8)
ax.annotate("", xy=(8.0, 2.4), xytext=(8.0, 5.4), arrowprops=dict(arrowstyle="->", color="#37474F"))
ax.annotate("", xy=(3.3, 1.8), xytext=(6.7, 1.8), arrowprops=dict(arrowstyle="->", color="#B71C1C", ls="--")); ax.text(5.0, 2.1, "avería (cualquier modo)", ha="center", fontsize=8, color="#B71C1C")
ax.set_title("(c) Modos del agente")
fig.tight_layout(); save(fig, "fig02_abstraccion_agente.png")

# ---- Fig. 3: topologías y conectividad algebraica -----------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.9), constrained_layout=True)
names = list(M["topo"].keys()); l2 = [M["topo"][k]["l2"] for k in names]
axs[0].bar(names, l2, color=COL[:5]); axs[0].set_yscale("log"); axs[0].set_ylabel("$\\lambda_2$ (conectividad algebraica)"); axs[0].set_title("(a) Topologías con 9 agentes")
for i, v in enumerate(l2): axs[0].text(i, v * 1.15, f"{v:.2f}".replace(".", ","), ha="center", fontsize=8)
axs[0].tick_params(axis="x", labelsize=8); axs[0].grid(alpha=.3, axis="y")
Ns = sorted(M["escala"]); axs[1].loglog(Ns, [M["escala"][N]["linea"] for N in Ns], "o-", label="línea"); axs[1].loglog(Ns, [M["escala"][N]["anillo"] for N in Ns], "s-", label="anillo")
axs[1].loglog(Ns, [10 / N ** 2 for N in Ns], "k:", lw=0.9, label="$\\propto 1/N^2$"); axs[1].set_xlabel("número de agentes N"); axs[1].set_ylabel("$\\lambda_2$")
axs[1].set_title("(b) Escalado de $\\lambda_2$"); axs[1].legend(fontsize=8); axs[1].grid(alpha=.3, which="both")
rng = np.random.default_rng(5); x0 = rng.normal(size=(9, 2)) * 5; Xr = np.random.default_rng(1).uniform(0, 12, (9, 2))
Ks = {"línea": G.line(9), "anillo": G.ring(9), "malla 3×3": G.grid(3, 3), "3 vecinos": G.knn(Xr, 3)}
for (nm, A), c in zip(Ks.items(), COL):
    eps = 0.9 / A.sum(axis=1).max(); tr = run_consensus(x0, A, eps, 80)
    d = [disagreement(x) for x in tr]; axs[2].semilogy(d, color=c, label=nm)
    axs[2].semilogy(d[0] * contraction_factor(A, eps) ** np.arange(81), color=c, ls=":", lw=1)
axs[2].set_xlabel("ciclos"); axs[2].set_ylabel("desacuerdo $\\|x-\\bar x\\|$ [m]"); axs[2].set_title("(c) Consenso: medido (línea) y teórico (puntos)"); axs[2].legend(fontsize=7.5); axs[2].grid(alpha=.3); axs[2].set_ylim(1e-8, 1e2)
save(fig, "fig03_topologias_consenso.png")

# ---- Fig. 4: consenso con fallos y formación -------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.0), constrained_layout=True)
A = G.grid(3, 3); xg = np.array([[8.0 * (i % 3), 8.0 * (i // 3)] for i in range(9)]) + np.random.default_rng(2).normal(size=(9, 2)) * 1.5
x0 = np.random.default_rng(6).uniform(0, 24, (9, 2)); tr = run_consensus(x0, A, 0.2, 60, p_fail=0.3, rng=np.random.default_rng(1))
for i in range(9): axs[0].plot(tr[:, i, 0], tr[:, i, 1], color=COL[i % 9], lw=1); axs[0].scatter(*tr[0, i], color=COL[i % 9], s=18); 
axs[0].scatter(*tr[-1].mean(axis=0), marker="x", s=80, color="k", zorder=5, label="promedio inicial"); axs[0].set_aspect("equal"); axs[0].legend(fontsize=8)
axs[0].set_title("(a) Consenso de posición con 30 % de enlaces caídos"); axs[0].set_xlabel("x [m]"); axs[0].set_ylabel("y [m]"); axs[0].grid(alpha=.3)
ps = sorted(M["fallos"]); axs[1].plot(ps, [M["fallos"][p]["ciclos"] for p in ps], "o-", color=COL[2], label="medido (media de 40 ensayos)")
axs[1].plot(ps, [M["fallos"][0.0]["ciclos"] / (1 - p) for p in ps], "k--", lw=1, label="$k_0/(1-p)$")
axs[1].set_xlabel("probabilidad de fallo de enlace p"); axs[1].set_ylabel("ciclos hasta desacuerdo < 1 cm"); axs[1].set_title("(b) Coste de la intermitencia (malla 3×3)"); axs[1].legend(fontsize=8); axs[1].grid(alpha=.3)
f = M["form"]; tr = f["traj"]
for i in range(6): axs[2].plot(tr[:, i, 0], tr[:, i, 1], color=COL[i], lw=1.2); axs[2].scatter(*tr[0, i], color=COL[i], s=20); axs[2].scatter(*tr[-1, i], color=COL[i], marker="s", s=50, ec="k", zorder=5)
fin = np.vstack([tr[-1], tr[-1][:1]]); axs[2].plot(fin[:, 0], fin[:, 1], "k-", lw=0.8)
axs[2].set_aspect("equal"); axs[2].grid(alpha=.3); axs[2].set_title(f"(c) Formación hexagonal de 3 m de radio ({f['ciclos']} ciclos)"); axs[2].set_xlabel("x [m]")
save(fig, "fig04_consenso_formacion.png")

# ---- Fig. 5: cobertura ---------------------------------------------------------------------------------
Qs, dAs = make_grid(side, 60); phis = density_gauss(Qs, SITES, [3.0] * 6, WEIGHTS)
X = X0.copy(); trL = [X.copy()]; H = [coverage_cost(X, Qs, phis, dAs)]
for _ in range(150):
    X, _ = lloyd_step(X, Qs, phis, 0.5, P.step); trL.append(X.copy()); H.append(coverage_cost(X, Qs, phis, dAs))
fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.1), constrained_layout=True)
for ax, Xk, ttl in ((axs[0], trL[0], "(a) Inicio (cúmulo junto al módulo)"), (axs[1], trL[-1], "(b) Tras 150 ciclos de Lloyd")):
    lab = voronoi_labels(Qs, Xk); ax.imshow(lab.reshape(60, 60), origin="lower", extent=[0, side, 0, side], cmap="tab10", alpha=0.25, vmin=0, vmax=9)
    ax.contour(np.linspace(0, side, 60), np.linspace(0, side, 60), phis.reshape(60, 60), levels=5, colors="#6D4C41", linewidths=0.6)
    ax.scatter(Xk[:, 0], Xk[:, 1], color="#1565C0", ec="k", s=45, zorder=5); ax.scatter(SITES[:, 0], SITES[:, 1], marker="*", s=90, color="#C62828", zorder=6)
    ax.set_aspect("equal"); ax.set_title(ttl); ax.set_xlim(0, side); ax.set_ylim(0, side)
for i in range(9): axs[1].plot(np.array(trL)[:, i, 0], np.array(trL)[:, i, 1], color="#1565C0", lw=0.6, alpha=0.6)
c = M["cob"]; axs[2].semilogy(H, color="#1565C0", label="Lloyd"); axs[2].axhline(c["Hgrid"], color="#2E7D32", ls="--", label="malla regular 3×3"); axs[2].axhline(c["Hrand"], color="#C62828", ls=":", label="posiciones al azar (media)")
axs[2].set_xlabel("ciclos"); axs[2].set_ylabel("coste de localización H"); axs[2].set_title("(c) Coste de cobertura"); axs[2].legend(fontsize=8); axs[2].grid(alpha=.3, which="both")
save(fig, "fig05_cobertura_lloyd.png")

# ---- Fig. 6: evitación ---------------------------------------------------------------------------------
e8 = M["evi"][(8, 0.5)]; e8n = M["evi"][(8, 0.0)]
fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.1), constrained_layout=True)
tr = e8["traj"]
for i in range(8): axs[0].plot(tr[:, i, 0], tr[:, i, 1], color=COL[i % 9], lw=1.4); axs[0].scatter(*tr[0, i], color=COL[i % 9], s=30, ec="k"); axs[0].scatter(*tr[-1, i], color=COL[i % 9], marker="s", s=40, ec="k")
axs[0].set_aspect("equal"); axs[0].grid(alpha=.3); axs[0].set_title("(a) Intercambio de posiciones antipodales (8 robots)"); axs[0].set_xlabel("x [m]"); axs[0].set_ylabel("y [m]")
axs[1].plot(e8["D"][:260], label="con giro (swirl = 0,5)"); axs[1].plot(e8n["D"][:260], label="sin giro"); axs[1].axhline(P.d_safe, color="k", ls="--", lw=1, label="separación mínima 2,5 m")
axs[1].set_xlabel("ciclos"); axs[1].set_ylabel("menor distancia entre centros [m]"); axs[1].set_title("(b) Separación mínima"); axs[1].legend(fontsize=8); axs[1].grid(alpha=.3)
Ns = [6, 8, 12]; w = 0.35; x = np.arange(3)
axs[2].bar(x - w / 2, [M["evi"][(n_, 0.0)]["ciclos"] for n_ in Ns], w, label="sin giro"); axs[2].bar(x + w / 2, [M["evi"][(n_, 0.5)]["ciclos"] for n_ in Ns], w, label="con giro")
axs[2].set_xticks(x); axs[2].set_xticklabels([f"{n_} robots" for n_ in Ns]); axs[2].set_ylabel("ciclos hasta que todos llegan"); axs[2].set_title("(c) Tiempo de cruce"); axs[2].legend(fontsize=8); axs[2].grid(alpha=.3, axis="y")
save(fig, "fig06_evitacion.png")

# ---- Fig. 7: asignación --------------------------------------------------------------------------------
o = M["mis"][None]; XA = o["trajA"][-1]
fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.1), constrained_layout=True)
ax = axs[0]; ax.scatter(XA[:, 0], XA[:, 1], color="#1565C0", ec="k", s=45, zorder=5); ax.scatter(SITES[:, 0], SITES[:, 1], marker="*", s=130, color="#C62828", zorder=5)
for i, j in enumerate(o["aH"]):
    if j >= 0: ax.plot([XA[i, 0], SITES[j, 0]], [XA[i, 1], SITES[j, 1]], color="#EF6C00", lw=1.6)
    else: ax.text(XA[i, 0] + 0.5, XA[i, 1] + 0.5, "libre", fontsize=7.5, color="#1565C0")
ax.set_aspect("equal"); ax.set_xlim(0, 30); ax.set_ylim(0, 30); ax.grid(alpha=.3); ax.set_title(f"(a) Asignación de 6 sitios a 9 robots (coste {o['costH']:.1f} m)")
a = M["asig"]; eps = sorted(a["res"], reverse=True)
axs[1].bar(range(3), [np.mean(a["res"][e]["gap"]) for e in eps], color="#5C6BC0", label="desviación media del óptimo [m]")
axs[1].plot(range(3), [e * 9 for e in eps], "k--o", label="cota teórica $n\\varepsilon$ [m]"); axs[1].set_yscale("log")
axs[1].set_xticks(range(3)); axs[1].set_xticklabels([f"$\\varepsilon$ = {e}".replace(".", ",") for e in eps]); axs[1].set_ylabel("m"); axs[1].set_title("(b) Subasta frente a Húngaro (200 instancias)"); axs[1].legend(fontsize=8); axs[1].grid(alpha=.3, axis="y", which="both")
axs[2].bar(range(3), [np.mean(a["res"][e]["rondas"]) for e in eps], color="#26A69A"); axs[2].set_yscale("log"); axs[2].set_xticks(range(3)); axs[2].set_xticklabels([f"$\\varepsilon$ = {e}".replace(".", ",") for e in eps])
axs[2].set_ylabel("rondas de puja"); axs[2].set_title("(c) Coste de comunicación de la subasta"); axs[2].grid(alpha=.3, axis="y", which="both")
save(fig, "fig07_asignacion.png")

# ---- Fig. 8: transporte cooperativo ---------------------------------------------------------------------
TR = M["trans"]; ks = list(range(1, 7))
fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.9), constrained_layout=True)
axs[0].step(ks, TR["rangos"], where="mid", color="#6A1B9A", lw=2); axs[0].scatter(ks, TR["rangos"], color="#6A1B9A"); axs[0].axhline(6, color="k", ls=":", lw=0.8)
axs[0].set_xlabel("robots que agarran el objeto k"); axs[0].set_ylabel("rango de la matriz de agarre G"); axs[0].set_title("(a) Grados de libertad controlables del objeto"); axs[0].set_ylim(0, 7); axs[0].grid(alpha=.3)
ms = np.logspace(2.5, 5.7, 50); axs[1].loglog(ms, [required_force(m, P.v_mean, P.cycle_time) for m in ms], color="#EF6C00", lw=2, label="fuerza para alcanzar 0,02 m/s en un ciclo")
for k in (1, 3, 7): axs[1].axhline(k * TR["f_max"], color="#546E7A", ls="--", lw=0.8); axs[1].text(ms[0] * 1.05, k * TR["f_max"] * 1.07, f"{k} robot(es): {k * TR['f_max']:.0f} N", fontsize=7.5, color="#37474F")
axs[1].set_xlabel("masa del objeto [kg]"); axs[1].set_ylabel("fuerza [N]"); axs[1].set_title("(b) Fuerza necesaria y capacidad (40 N por robot)"); axs[1].legend(fontsize=7.5, loc="lower right"); axs[1].grid(alpha=.3, which="both")
pts = np.array([[1.0, 0], [-0.5, 0.87], [-0.5, -0.87], [0, 1.0], [0, -1.0]])
ax = axs[2]; ax.add_patch(Circle((0, 0), 0.8, fc="#D7CCC8", ec="#6D4C41")); ax.text(0, 0, "objeto", ha="center", va="center", fontsize=8)
pp = np.array([[1.0, 0.0], [-0.5, 0.87], [-0.5, -0.87]]) * 1.35
for i, q in enumerate(pp):
    ax.add_patch(Circle(q, P.footprint * 0.5, fc="#E3F2FD", ec=COL[i])); ax.scatter(*q, color=COL[i], s=30); ax.add_patch(FancyArrowPatch(q, q * 0.62, arrowstyle="-|>", mutation_scale=10, color=COL[i], lw=1.8))
ax.set_aspect("equal"); ax.set_xlim(-2.4, 2.4); ax.set_ylim(-2.4, 2.4); ax.axis("off"); ax.set_title("(c) Tres robots no alineados (mínimo para 6 g.d.l.)")
save(fig, "fig08_transporte_cooperativo.png")

# ---- Fig. 9: misión integrada ---------------------------------------------------------------------------
m0, m5 = M["mis"][None], M["mis"][5]
fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.2), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.1, 1.3, 0.9]))
ax = axs[0]; trA, trC = m5["trajA"], m5["trajC"]
for i in range(9):
    ax.plot(trA[:, i, 0], trA[:, i, 1], color="#90A4AE", lw=0.8); ax.plot(trC[:, i, 0], trC[:, i, 1], color=COL[i % 9], lw=1.6)
ax.scatter(SITES[:, 0], SITES[:, 1], marker="*", s=130, color="#C62828", zorder=6)
ax.scatter(trC[-1][m5["fail_ids"], 0], trC[-1][m5["fail_ids"], 1], marker="X", s=90, color="k", zorder=7, label="robot averiado")
ax.scatter(X0[:, 0], X0[:, 1], s=22, color="#37474F", zorder=4); ax.set_aspect("equal"); ax.set_xlim(0, 30); ax.set_ylim(0, 30); ax.grid(alpha=.3); ax.legend(fontsize=8, loc="upper left")
ax.set_title("(a) Trayectorias (gris: despliegue; color: tránsito)")
ax = axs[1]; ph = [("despliegue (cobertura)", m5["cA"], "#90A4AE"), ("asignación", 1, "#5C6BC0"), ("tránsito + reasignación", m5["cC"], "#EF6C00"), ("perforación", m5["cD"], "#2E7D32")]
t_ = 0
for k, (nm, dur, c) in enumerate(ph):
    ax.barh(0, dur, left=t_, color=c, ec="k"); ax.text(t_ + dur / 2, 0.0 if dur > 45 else -0.45, nm if dur > 3 else "", ha="center", va="center", fontsize=8, color="w" if dur > 45 else "k")
    t_ += dur
ax.axvline(m5["cA"] + 1 + 5, color="k", ls="--"); ax.text(m5["cA"] + 9, 0.55, "avería de 2 robots", fontsize=8)
ax.set_yticks([]); ax.set_xlabel("ciclos de marcha (1 ciclo = 15 s)"); ax.set_title(f"(b) Línea de tiempo: {m5['total_cycles']} ciclos = {m5['total_hours']:.2f} h"); ax.set_ylim(-0.7, 0.8)
ax = axs[2]; keys = [None, 5, 8, 12]; labs = ["sin avería", "avería ciclo 5", "avería ciclo 8", "avería ciclo 12"]
ax.bar(range(4), [M["mis"][k]["sites_done"] for k in keys], color=["#2E7D32", "#2E7D32", "#EF6C00", "#C62828"]); ax.set_xticks(range(4)); ax.set_xticklabels(labs, rotation=20, fontsize=8)
for i, k in enumerate(keys): ax.text(i, M["mis"][k]["sites_done"] + 0.1, f"{M['mis'][k]['sites_done']}", ha="center")
ax.set_ylabel("sitios perforados (de 6)"); ax.set_ylim(0, 7); ax.set_title("(c) Resiliencia a la avería de 2 robots"); ax.grid(alpha=.3, axis="y")
save(fig, "fig09_mision_integrada.png")

# ---- Fig. 10: arquitectura ---------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.8, 4.8)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5.6)
USES = {"graphs.py": "—", "consensus.py": "graphs", "coverage.py": "—", "avoidance.py": "—", "allocation.py": "scipy (Húngaro)", "transport.py": "—", "agent.py": "—",
        "mission.py": "coverage, allocation, avoidance, graphs, agent"}
pos = {"agent.py": (0.2, 4.2, "parámetros del RT-3 como agente:\npaso, ciclo, huella, alcance"), "graphs.py": (3.6, 4.2, "grafos, Laplaciano, $\\lambda_2$,\ntopologías"),
       "consensus.py": (7.0, 4.2, "consenso, formación,\nfallos de enlaces"), "coverage.py": (0.2, 2.8, "cobertura de Lloyd\n(Voronoi sobre malla)"),
       "avoidance.py": (3.6, 2.8, "campo potencial + giro\n+ filtro de seguridad"), "allocation.py": (7.0, 2.8, "Húngaro y subasta\nde Bertsekas"),
       "transport.py": (0.2, 1.4, "matriz de agarre,\ntiempo de transporte"), "mission.py": (3.6, 1.4, "misión integrada:\ndespliegue → asignación → tránsito → trabajo")}
for name, (x, y, txt) in pos.items():
    ax.add_patch(FancyBboxPatch((x, y), 2.8, 1.1, boxstyle="round,pad=0.05", fc="#ECEFF1", ec="#37474F"))
    ax.text(x + 1.4, y + 0.80, name, ha="center", weight="bold", fontsize=9); ax.text(x + 1.4, y + 0.40, txt, ha="center", fontsize=7.2)
    ax.text(x + 1.4, y + 0.08, "usa: " + USES[name], ha="center", fontsize=6.8, color="#546E7A", style="italic")
ax.set_title("Arquitectura del paquete swarm", fontsize=10)
save(fig, "fig10_arquitectura_codigo.png")
print("Listo.")
