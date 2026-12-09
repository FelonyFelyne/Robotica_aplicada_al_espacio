"""Genera las figuras del capítulo en ./figuras (PNG, 200 dpi).   Uso:  python scripts/generar_figuras.py"""
import os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Circle, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from capture.orbit import cw_propagate, mean_motion, RE
from capture.target import Target, propagate_attitude
from capture.chaser import ChaserParams, Timeline
from capture.contact import required_thrust, max_tumble_rate
import metricas
from metricas import N_ORB, T_ORB, W_BASE, W_MOD

OUT = os.path.join(os.path.dirname(HERE), "figuras"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "savefig.dpi": 200, "savefig.bbox": "tight"})
COL = ["#1565C0", "#2E7D32", "#EF6C00", "#6A1B9A", "#C62828", "#00838F"]
TG = Target(); CP = ChaserParams(); TL = Timeline()


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("  ->", name)


t0 = time.time(); M = metricas.calcular(); print("métricas calculadas en %.0f s" % (time.time() - t0))
sim = M["fin"]["sim"]; t = sim["t"]
ph = [0, TL.T1, TL.T1 + TL.T2, TL.T1 + TL.T2 + TL.T3, TL.total]
phn = ["acercamiento\nV-bar", "sincronización", "asentamiento", "cierre"]

# ---- Fig. 1: escenario --------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10.5, 3.9)); ax.set_xlim(-12.5, 3.2); ax.set_ylim(-2.2, 2.2); ax.axis("off")
ax.add_patch(Rectangle((-0.35, -0.35), 0.7, 0.7, fc="#B0BEC5", ec="#37474F")); ax.text(0, -0.75, "objetivo\n(en rotación)", ha="center", fontsize=8)
xs = [-10.8, -6.2, -2.4]; labs = ["inicio\n−1000 m", "espera 1\n−100 m", "espera 2\n−15 m"]
for x, l in zip(xs, labs):
    ax.add_patch(Circle((x, 0), 0.22, fc="#1565C0", ec="k")); ax.text(x, -0.65, l, ha="center", fontsize=8)
ax.annotate("", xy=(xs[1] - 0.3, 0.9), xytext=(xs[0] + 0.3, 0.9), arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.4", color="#EF6C00", lw=1.8))
ax.text((xs[0] + xs[1]) / 2, 1.75, "salto 1: dos impulsos\n(medio período orbital)", ha="center", fontsize=8, color="#E65100")
ax.annotate("", xy=(xs[2] - 0.3, 0.9), xytext=(xs[1] + 0.3, 0.9), arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.4", color="#EF6C00", lw=1.8))
ax.text((xs[1] + xs[2]) / 2, 1.75, "salto 2\n(cuarto de período)", ha="center", fontsize=8, color="#E65100")
th = np.linspace(0, 2 * np.pi, 100); ax.plot(1.9 * np.cos(th) * 0.45 + 0, 1.0 * np.sin(th) * 0.0, alpha=0)
ax.add_patch(Circle((0, 0), 1.0, fill=False, ls="--", ec="#2E7D32")); ax.text(1.05, 0.95, "trayectoria circular\ndel agarre (sincronizada)", fontsize=8, color="#1B5E20")
ax.annotate("", xy=(-0.9, 0.4), xytext=(xs[2] + 0.3, 0.0), arrowprops=dict(arrowstyle="->", color="#2E7D32", lw=2, connectionstyle="arc3,rad=0.3"))
ax.text(-1.9, 1.15, "acercamiento V-bar,\nfusión y cierre", fontsize=8, color="#1B5E20", ha="center")
ax.annotate("", xy=(3.0, -1.9), xytext=(-12.2, -1.9), arrowprops=dict(arrowstyle="->", color="#546E7A")); ax.text(2.9, -2.15, "y (a lo largo de la trayectoria)", ha="right", fontsize=8, color="#546E7A")
ax.set_title("Perfil de la misión (esquema, sin escala): del largo alcance a la captura")
save(fig, "fig01_escenario.png")

# ---- Fig. 2: abstracción ---------------------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.2))
ax = axs[0]; ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 3.2); ax.set_aspect("equal"); ax.axis("off")
ax.add_patch(Circle((0, 0), 2.5, fill=False, ls=":", ec="#90A4AE")); ax.text(0, -3.05, "órbita circular (n)", ha="center", fontsize=8, color="#546E7A")
ax.add_patch(Circle((0, 0), 0.5, fc="#B3E5FC", ec="#0277BD")); ax.text(0, 0, "Tierra", ha="center", va="center", fontsize=8)
pt = np.array([2.5 * np.cos(0.5), 2.5 * np.sin(0.5)]); ex = pt / 2.5; ey = np.array([-ex[1], ex[0]])
ax.scatter(*pt, s=90, color="#C62828", zorder=5); ax.text(pt[0] - 0.15, pt[1] + 0.55, "objetivo (origen de LVLH)", fontsize=8, ha="center")
for v, c, l in ((ex, "#C62828", "x radial"), (ey, "#2E7D32", "y along-track")):
    ax.add_patch(FancyArrowPatch(pt, pt + 0.9 * v, arrowstyle="-|>", mutation_scale=10, color=c, lw=1.6)); ax.text(*(pt + 1.0 * v), l, color=c, fontsize=8)
pc = pt - 1.2 * ey - 0.1 * ex; ax.scatter(*pc, s=60, color="#1565C0", zorder=5); ax.text(pc[0] - 0.2, pc[1] - 0.45, "cazador", fontsize=8, color="#1565C0", ha="center")
ax.annotate("", xy=pt - 0.2 * ey, xytext=pc + 0.2 * ey, arrowprops=dict(arrowstyle="<->", color="#546E7A")); ax.text(0.05, 1.8, "p(t) en LVLH", fontsize=8, color="#546E7A")
ax.set_title("(a) Marcos: inercial, LVLH (gira a n) y cuerpos")
ax = axs[1]; ax.set_xlim(-3, 3); ax.set_ylim(-2.4, 2.4); ax.set_aspect("equal"); ax.axis("off")
ax.add_patch(Rectangle((-1, -0.75), 2, 1.5, fc="#CFD8DC", ec="#37474F", lw=1.5))
ax.add_patch(FancyArrowPatch((1.0, 0), (2.6, 0), arrowstyle="-|>", mutation_scale=12, color="#EF6C00", lw=2)); ax.text(2.0, 0.2, "$a_h$ (eje de aproximación)", fontsize=8, color="#E65100", ha="center")
ax.scatter(1.0, 0, s=80, color="#EF6C00", zorder=5); ax.text(0.65, -0.35, "agarre $r_h$", fontsize=8, color="#E65100")
ax.add_patch(FancyArrowPatch((0, 0), (0, 1.9), arrowstyle="-|>", mutation_scale=12, color="#6A1B9A", lw=2)); ax.text(0.1, 2.0, "$\\omega$ (giro libre)", fontsize=8, color="#6A1B9A")
ax.add_patch(Circle((2.6, 0), 0.0)); ax.scatter(2.6, 0, marker="s", s=90, color="#1565C0", zorder=5); ax.text(2.6, -0.45, "cazador\n(garra a $L_g$)", fontsize=8, color="#1565C0", ha="center")
ax.text(0, -1.3, "$I\\,\\dot\\omega = -\\omega\\times I\\omega$\n$T$ y $|H|$ constantes", ha="center", fontsize=9)
ax.set_title("(b) Objetivo no cooperativo y punto de agarre")
ax = axs[2]; ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
fases = ["largo alcance\n(saltos de dos impulsos)", "espera en V-bar", "acercamiento y fusión\n(sincronización)", "asentamiento\na $s_0$", "cierre y captura"]
for i, f in enumerate(fases):
    y = 9.0 - i * 2.0
    ax.add_patch(FancyBboxPatch((1.2, y - 0.7), 7.6, 1.4, boxstyle="round,pad=0.05", fc=["#E3F2FD", "#E8F5E9", "#FFF3E0", "#F3E5F5", "#FFEBEE"][i], ec="#37474F")); ax.text(5.0, y, f, ha="center", va="center", fontsize=8.5)
    if i < 4: ax.annotate("", xy=(5, y - 1.3), xytext=(5, y - 0.75), arrowprops=dict(arrowstyle="->", color="#37474F"))
ax.set_title("(c) Fases")
fig.tight_layout(); save(fig, "fig02_abstraccion.png")

# ---- Fig. 3: CW ---------------------------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.1), constrained_layout=True)
ts = np.linspace(0, 2 * T_ORB, 400)
for (x0, vy), c, lab in (((100.0, -2 * N_ORB * 100.0), COL[0], "órbita cerrada 2:1 (sin deriva)"), ((100.0, -2 * N_ORB * 100.0 + 0.05), COL[2], "con $\\dot y_0$ distinto: deriva")):
    tr = np.array([cw_propagate(np.array([x0, 0, 0.0]), np.array([0, vy, 0.0]), N_ORB, tt)[0] for tt in ts]); axs[0].plot(tr[:, 1], tr[:, 0], color=c, label=lab)
axs[0].scatter(0, 0, marker="s", color="k", label="objetivo"); axs[0].set_xlabel("y (along-track) [m]"); axs[0].set_ylabel("x (radial) [m]"); axs[0].set_title("(a) Movimiento relativo libre (2 órbitas)"); axs[0].legend(fontsize=7.5); axs[0].grid(alpha=.3)
tab = M["cw"]["tabla"]; offs = [100.0, 1000.0, 10000.0]; x = np.arange(3); w = 0.35
axs[1].bar(x - w / 2, [100 * tab[(o, 1)][1] for o in offs], w, label="1 órbita"); axs[1].bar(x + w / 2, [100 * tab[(o, 5)][1] for o in offs], w, label="5 órbitas")
axs[1].set_xticks(x); axs[1].set_xticklabels(["100 m", "1 km", "10 km"]); axs[1].set_yscale("log"); axs[1].set_ylabel("error de CW frente al modelo no lineal [% de la separación]"); axs[1].set_title("(b) Validez de la linealización"); axs[1].legend(fontsize=8); axs[1].grid(alpha=.3, axis="y", which="both")
p0 = np.array([0, -1000.0, 0]); from capture.orbit import two_impulse
dv1, dv2, _ = two_impulse(p0, np.zeros(3), np.array([0, -100.0, 0]), T_ORB / 2, N_ORB); tt = np.linspace(0, T_ORB / 2, 200)
tr = np.array([cw_propagate(p0, dv1, N_ORB, q)[0] for q in tt]); axs[2].plot(tr[:, 1], tr[:, 0], color=COL[2], lw=2)
axs[2].scatter([-1000, -100], [0, 0], color=COL[0], zorder=5); axs[2].text(-960, -40, f"Δv₁ = {np.linalg.norm(dv1):.2f} m/s", fontsize=8); axs[2].text(-340, -40, f"Δv₂ = {np.linalg.norm(dv2):.2f} m/s", fontsize=8)
axs[2].set_xlabel("y [m]"); axs[2].set_ylabel("x [m]"); axs[2].set_title("(c) Salto en V-bar de −1000 a −100 m"); axs[2].grid(alpha=.3)
save(fig, "fig03_movimiento_relativo.png")

# ---- Fig. 4: largo alcance ---------------------------------------------------------------------------------
L = M["lejos"]; fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.9), constrained_layout=True)
dv = np.where(L["dvT"] > 3.5, np.nan, L["dvT"]); axs[0].plot(L["Ts"] / T_ORB, dv, color=COL[0]); axs[0].axvline(1.43, color="k", ls=":", lw=0.9); axs[0].text(1.46, 2.6, "$4\\sin nT = 3nT$:\nsingular", fontsize=8)
axs[0].set_xlabel("duración del salto [órbitas]"); axs[0].set_ylabel("Δv total (2 impulsos) [m/s]"); axs[0].set_title("(a) Salto −1000 → −100 m"); axs[0].set_ylim(0, 3.6); axs[0].grid(alpha=.3)
names = ["salto 1\n(−1000 → −100 m)", "salto 2\n(−100 → −15 m)"]
axs[1].bar(range(2), [h["dv"] for h in L["plan"]], color=[COL[2], COL[1]])
for i, h in enumerate(L["plan"]): axs[1].text(i, h["dv"] * 1.03, f"{h['dv']:.2f} m/s · {h['T'] / 60:.0f} min".replace(".", ","), ha="center", fontsize=8)
axs[1].set_ylim(0, 0.6); axs[1].set_xticks(range(2)); axs[1].set_xticklabels(names, fontsize=8); axs[1].set_ylabel("Δv [m/s]"); axs[1].set_title(f"(b) Plan de largo alcance: {L['dv_total']:.2f} m/s, {L['t_total'] / 60:.0f} min".replace(".", ",")); axs[1].grid(alpha=.3, axis="y")
axs[2].bar(range(2), L["miss"], color=[COL[2], COL[1]]); axs[2].set_yscale("log"); axs[2].set_xticks(range(2)); axs[2].set_xticklabels(names, fontsize=8)
for i, m in enumerate(L["miss"]): axs[2].text(i, m * 1.2, f"{m:.3f} m".replace(".", ","), ha="center", fontsize=8)
axs[2].set_ylabel("error de llegada con el modelo no lineal [m]"); axs[2].set_title("(c) El plan de CW sobre la dinámica no lineal"); axs[2].grid(alpha=.3, axis="y", which="both")
save(fig, "fig04_largo_alcance.png")

# ---- Fig. 5: rotación del objetivo ------------------------------------------------------------------------
G_ = M["giros"]; ks = list(G_.keys()); fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.9), constrained_layout=True)
h = G_["eje intermedio (x)"]["h"]
for j, (lab, c) in enumerate((("$\\omega_x$", COL[0]), ("$\\omega_y$", COL[1]), ("$\\omega_z$", COL[2]))): axs[0].plot(h.t, np.degrees(h.w[:, j]), color=c, label=lab)
axs[0].set_xlabel("t [s]"); axs[0].set_ylabel("°/s"); axs[0].set_title("(a) Giro alrededor del eje intermedio: vuelcos"); axs[0].legend(fontsize=8, ncol=3); axs[0].grid(alpha=.3)
for k, c in zip(ks, COL): axs[1].plot(G_[k]["h"].t, np.degrees(np.linalg.norm(G_[k]["h"].w[:, [0, 1, 2]] * np.array([1, 0, 0]), axis=1)) if False else np.degrees(G_[k]["h"].w[:, 0]), color=c, label=k)
axs[1].set_xlabel("t [s]"); axs[1].set_ylabel("$\\omega_x$ [°/s]"); axs[1].set_title("(b) Estabilidad según el eje de giro"); axs[1].legend(fontsize=7, loc="lower left"); axs[1].grid(alpha=.3)
axs[2].bar(range(4), [max(G_[k]["dT"], 1e-16) for k in ks], 0.4, label="energía $T$", color=COL[0]); axs[2].bar(np.arange(4) + 0.4, [max(G_[k]["dH"], 1e-16) for k in ks], 0.4, label="momento $|H|$", color=COL[2])
axs[2].set_yscale("log"); axs[2].set_xticks(np.arange(4) + 0.2); axs[2].set_xticklabels(["mayor", "intermedio", "menor", "general"], fontsize=8); axs[2].set_ylabel("deriva relativa tras 1500 s"); axs[2].set_title("(c) Invariantes de la integración RK4"); axs[2].legend(fontsize=8); axs[2].grid(alpha=.3, axis="y", which="both")
save(fig, "fig05_rotacion_objetivo.png")

# ---- Fig. 6: punto de agarre -------------------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.9), constrained_layout=True)
for k, c in zip(ks, COL): axs[0].plot(G_[k]["h"].t[:2400], 100 * G_[k]["v"][:2401][:2400], color=c, label=k)
axs[0].set_xlabel("t [s]"); axs[0].set_ylabel("velocidad del agarre [cm/s]"); axs[0].set_title("(a) Velocidad inercial del agarre (+x, 1 m del CdM)"); axs[0].legend(fontsize=7); axs[0].grid(alpha=.3)
P = M["pts"]; faces = ["+x", "+y", "+z"]; axs[1].bar(range(3), [100 * P[f]["vrms"] for f in faces], color=[COL[0], COL[1], COL[2]])
for i, f in enumerate(faces): axs[1].text(i, 100 * P[f]["vrms"] * 1.02, f"{100 * P[f]['vrms']:.1f}".replace(".", ","), ha="center", fontsize=8)
axs[1].set_xticks(range(3)); axs[1].set_xticklabels(["cara ±x", "cara ±y", "cara ±z"]); axs[1].set_ylabel("velocidad RMS [cm/s]"); axs[1].set_title("(b) Velocidad RMS según la cara (giro general)"); axs[1].grid(alpha=.3, axis="y")
ws = np.linspace(0.5, 12, 100); rho = M["barr"]["rho"]
for r_, c in ((rho, COL[4]), (3.5, COL[1])): axs[2].plot(ws, [required_thrust(CP.mass, np.radians(x), r_) for x in ws], color=c, label=f"ρ = {r_:.1f} m".replace(".", ","))
for F in (20, 40, 80): axs[2].axhline(F, color="#78909C", ls="--", lw=0.8); axs[2].text(0.6, F * 1.04, f"{F} N", fontsize=7.5)
axs[2].set_xlabel("velocidad de giro [°/s]"); axs[2].set_ylabel("empuje necesario $m\\omega^2\\rho$ [N]"); axs[2].set_title("(c) Empuje para sostener la sincronización"); axs[2].legend(fontsize=8); axs[2].set_ylim(0, 110); axs[2].grid(alpha=.3)
save(fig, "fig06_punto_de_agarre.png")

# ---- Fig. 7: aproximación final ----------------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.1), constrained_layout=True)
p = sim["p"]; pr = sim["ref"]["p_hs"]; ax = axs[0]
ax.plot(pr[:, 1], pr[:, 0], color="#90A4AE", lw=1, label="punto de espera del agarre"); ax.plot(p[:, 1], p[:, 0], color=COL[0], lw=1.6, label="cazador (CdM)")
for k_, nm in zip(ph[:4], phn): i = int(k_ / sim["dt"]); ax.scatter(p[i, 1], p[i, 0], color=COL[2], s=25, zorder=5)
ax.scatter(0, 0, marker="s", s=60, color="k"); ax.set_aspect("equal"); ax.set_xlabel("y [m]"); ax.set_ylabel("x [m]"); ax.set_title("(a) Trayectoria en el plano orbital (LVLH)"); ax.legend(fontsize=7.5); ax.grid(alpha=.3)
ax = axs[1]; ax.plot(t, sim["dist_cm"], color=COL[0], label="distancia al CdM del objetivo"); ax.axhline(M["fin"]["dist_min"], color="k", ls=":", lw=0.8)
ax.plot(t, np.linalg.norm(sim["v"], axis=1) * 10, color=COL[1], label="velocidad relativa × 10 [m/s]")
for a_, b_, n_ in zip(ph[:-1], ph[1:], phn): ax.axvspan(a_, b_, alpha=0.06, color=COL[2] if phn.index(n_) % 2 else COL[0]); ax.text((a_ + b_) / 2, 14.2, n_, ha="center", fontsize=7)
ax.set_ylim(0, 16); ax.set_xlabel("t [s]"); ax.set_ylabel("m"); ax.set_title("(b) Distancia y velocidad"); ax.legend(fontsize=7.5, loc="center right"); ax.grid(alpha=.3)
ax = axs[2]; ax.plot(t[:-1], np.linalg.norm(sim["u"], axis=1), color=COL[4], label="empuje [N]"); ax.axhline(CP.F_max, color=COL[4], ls="--", lw=0.8)
ax.plot(t[:-1], np.linalg.norm(sim["tau"], axis=1) * 10, color=COL[3], label="par × 10 [N·m]"); ax.axhline(CP.T_max * 10, color=COL[3], ls="--", lw=0.8)
ax.set_xlabel("t [s]"); ax.set_title(f"(c) Esfuerzo de control (Δv = {M['fin']['dv']:.1f} m/s)".replace(".", ",")); ax.legend(fontsize=7.5); ax.grid(alpha=.3)
save(fig, "fig07_aproximacion_final.png")

# ---- Fig. 8: errores de sincronización ----------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.9), constrained_layout=True)
axs[0].semilogy(t, sim["tip_err"], color=COL[0]); axs[0].axhline(0.05, color="k", ls="--", lw=0.9); axs[0].text(5, 0.056, "tolerancia 5 cm", fontsize=8)
axs[0].set_xlabel("t [s]"); axs[0].set_ylabel("error de posición de la garra [m]"); axs[0].set_title("(a) Posición"); axs[0].grid(alpha=.3, which="both")
axs[1].semilogy(t, sim["tip_vrel"], color=COL[1]); axs[1].axhline(0.03, color="k", ls="--", lw=0.9); axs[1].text(5, 0.033, "tolerancia 3 cm/s", fontsize=8)
axs[1].set_xlabel("t [s]"); axs[1].set_ylabel("velocidad relativa de la garra [m/s]"); axs[1].set_title("(b) Velocidad relativa"); axs[1].grid(alpha=.3, which="both")
axs[2].semilogy(t, np.degrees(sim["att_err"]), color=COL[3], label="actitud [°]"); axs[2].semilogy(t, np.degrees(sim["w_err"]), color=COL[2], label="velocidad angular [°/s]"); axs[2].axhline(3.0, color="k", ls="--", lw=0.9)
axs[2].set_xlabel("t [s]"); axs[2].set_title("(c) Sincronización de la actitud"); axs[2].legend(fontsize=8); axs[2].grid(alpha=.3, which="both")
for ax in axs:
    for a_ in ph[1:-1]: ax.axvline(a_, color="#B0BEC5", lw=0.7)
save(fig, "fig08_errores_sincronizacion.png")

# ---- Fig. 9: barrido ----------------------------------------------------------------------------------------
B = M["barr"]; fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.0), constrained_layout=True)
ax = axs[0]
for (F, k), r in B["res"].items(): ax.scatter(r["w_deg"], F, marker="o" if r["ok"] else "x", s=70, color="#2E7D32" if r["ok"] else "#C62828")
Fs = np.linspace(15, 90, 100); ax.plot([np.degrees(max_tumble_rate(F, CP.mass, B["rho"])) for F in Fs], Fs, color="k", ls="--", label="cota analítica $\\sqrt{F/(m\\rho)}$")
ax.set_xlabel("velocidad de giro del objetivo [°/s]"); ax.set_ylabel("empuje máximo del cazador [N]"); ax.set_title("(a) Captura lograda (○) o fallida (×)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
ax = axs[1]
for F, c in zip(B["Fs"], COL): ax.plot([B["res"][(F, k)]["w_deg"] for k in B["ks"]], [B["res"][(F, k)]["dv"] for k in B["ks"]], "o-", color=c, label=f"{F:.0f} N")
ax.set_xlabel("velocidad de giro [°/s]"); ax.set_ylabel("Δv de la aproximación final [m/s]"); ax.set_title("(b) Combustible"); ax.legend(fontsize=8, title="empuje máx."); ax.grid(alpha=.3)
save(fig, "fig09_barrido_giro.png")

# ---- Fig. 10: sesgo, contacto y casos --------------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.9), constrained_layout=True)
S = M["sesgo"]; bs = sorted(S)
axs[0].plot(bs, [100 * S[b]["pos"] for b in bs], "o-", color=COL[0]); axs[0].axhline(5, color="k", ls="--", lw=0.9); axs[0].text(0.1, 5.4, "tolerancia 5 cm", fontsize=8)
axs[0].set_xlabel("sesgo de actitud del estimador [°]"); axs[0].set_ylabel("error de posición de la garra [cm]"); axs[0].set_title("(a) Sensibilidad al error de estimación"); axs[0].grid(alpha=.3)
C = M["contacto"]; axs[1].bar(["sin sincronizar", "sincronizado"], [C["I_sin"], C["I_con"]], color=[COL[4], COL[1]]); axs[1].set_yscale("log")
for i, v in enumerate([C["I_sin"], C["I_con"]]): axs[1].text(i, v * 1.15, f"{v:.1f} N·s".replace(".", ","), ha="center", fontsize=8)
axs[1].set_ylabel("impulso del primer contacto [N·s]"); axs[1].set_title("(b) Contacto con y sin sincronización"); axs[1].grid(alpha=.3, axis="y", which="both")
cs = list(M["casos"].keys()); axs[2].bar(range(4), [M["casos"][k]["dv"] for k in cs], color=COL[:4]); axs[2].set_xticks(range(4)); axs[2].set_xticklabels(["mayor", "intermedio", "menor", "general"], fontsize=8)
axs[2].set_ylabel("Δv de la aproximación final [m/s]"); axs[2].set_title("(c) Combustible según el tipo de giro"); axs[2].grid(alpha=.3, axis="y")
save(fig, "fig10_sesgo_contacto.png")

# ---- Fig. 11: arquitectura ------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.8, 4.8)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5.6)
USES = {"rotation.py": "—", "orbit.py": "—", "target.py": "rotation", "chaser.py": "orbit, target, rotation", "rendezvous.py": "orbit", "contact.py": "—"}
pos = {"rotation.py": (0.2, 4.2, "hat/vee, exp/log de SO(3),\nángulo entre rotaciones"), "orbit.py": (3.6, 4.2, "Clohessy-Wiltshire, STM,\ntransferencias, Kepler RK4"),
       "target.py": (7.0, 4.2, "rotación libre (Euler),\ninvariantes, cinemática del agarre"), "rendezvous.py": (0.2, 2.8, "saltos V-bar de\ndos impulsos, Δv"),
       "chaser.py": (3.6, 2.8, "referencia, control de traslación\ny de actitud (SO(3)), simulación"), "contact.py": (7.0, 2.8, "masa reducida, impulso,\nlímite de giro sincronizable")}
for name, (x, y, txt) in pos.items():
    ax.add_patch(FancyBboxPatch((x, y), 2.8, 1.1, boxstyle="round,pad=0.05", fc="#ECEFF1", ec="#37474F"))
    ax.text(x + 1.4, y + 0.80, name, ha="center", weight="bold", fontsize=9); ax.text(x + 1.4, y + 0.40, txt, ha="center", fontsize=7.2)
    ax.text(x + 1.4, y + 0.08, "usa: " + USES[name], ha="center", fontsize=6.8, color="#546E7A", style="italic")
ax.add_patch(FancyBboxPatch((2.5, 1.2), 5.0, 1.1, boxstyle="round,pad=0.05", fc="#FFF8E1", ec="#37474F"))
ax.text(5.0, 1.95, "scripts/metricas.py · generar_figuras.py · tests", ha="center", weight="bold", fontsize=9); ax.text(5.0, 1.5, "experimentos, figuras y verificación", ha="center", fontsize=7.5)
ax.set_title("Arquitectura del paquete capture", fontsize=10)
save(fig, "fig11_arquitectura_codigo.png")
print("Listo.")
