"""Cifras que se citan en el capítulo (experimentos numéricos). Uso: python scripts/metricas.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from swarm import graphs as G
from swarm.consensus import *
from swarm.coverage import make_grid, density_gauss, coverage_cost, lloyd_step
from swarm.avoidance import go_to
from swarm.allocation import cost_matrix, hungarian, auction, total_cost
from swarm.transport import grasp_matrix, wrench_rank, transport_time, max_accel, required_force, robots_needed
from swarm.mission import run_mission, scenario
from swarm.agent import AgentParams


def tasa_medida(traj, k0=3, k1=80):
    """Factor de contracción medido: pendiente (en escala logarítmica) del desacuerdo mientras sea > 1e-9 m."""
    d = np.array([disagreement(x) for x in traj]); k = np.arange(len(d))
    sel = (k >= k0) & (k <= k1) & (d > 1e-9)
    return float(np.exp(np.polyfit(k[sel], np.log(d[sel]), 1)[0]))


def topologias(N=9, seed=1):
    rng = np.random.default_rng(seed); X = rng.uniform(0, 12, size=(N, 2))
    Ks = {"línea": G.line(N), "anillo": G.ring(N), "malla 3×3": G.grid(3, 3), "3 vecinos": G.knn(X, 3), "completo": G.complete(N)}
    out = {}
    for nm, A in Ks.items():
        eps = 0.9 / A.sum(axis=1).max()
        x0 = np.random.default_rng(5).normal(size=(N, 2)) * 5
        tr = run_consensus(x0, A, eps, 200)
        out[nm] = dict(l2=G.lambda2(A), lmax=G.lambda_max(A), eps=eps, rho_teo=contraction_factor(A, eps), rho_med=tasa_medida(tr),
                       aristas=int(A.sum() / 2), conexo=G.is_connected(A))
    return out


def escala_l2():
    return {N: dict(linea=G.lambda2(G.line(N)), anillo=G.lambda2(G.ring(N))) for N in (5, 9, 16, 25, 49)}


def fallos_enlaces(ps=(0.0, 0.2, 0.4, 0.6), runs=40):
    N = 9; A = G.grid(3, 3); eps = 0.9 / A.sum(axis=1).max(); res = {}
    for p in ps:
        ks = []
        for r in range(runs):
            rng = np.random.default_rng(100 + r)
            x0 = np.random.default_rng(5).normal(size=(N, 2)) * 5
            tr = run_consensus(x0, A, eps, 600, p_fail=p, rng=rng)
            d = np.array([disagreement(x) for x in tr]); ks.append(int(np.argmax(d < 0.01)) if (d < 0.01).any() else 600)
        res[p] = dict(ciclos=float(np.mean(ks)), media=float(np.mean(ks)), l2_esp=(1 - p) * G.lambda2(A))
    return res


def formacion():
    N = 6; ang = np.arange(N) * 2 * np.pi / N; d = 3.0 * np.column_stack([np.cos(ang), np.sin(ang)])
    A = G.ring(N); eps = 0.3; p = AgentParams()
    rng = np.random.default_rng(3); x0 = np.array([8.0, 8.0]) + rng.normal(size=(N, 2)) * 1.5
    tr = run_formation(x0, A, d, eps, 300, smax=p.step)
    err = lambda x: float(np.max(np.linalg.norm((x - d) - (x - d).mean(axis=0), axis=1)))
    e = np.array([err(x) for x in tr]); k_ok = int(np.argmax(e < 0.05))
    # con un líder anclado en el centro deseado (agente 0): la formación se ancla al sitio
    site = np.array([20.0, 12.0]); x0b = x0.copy(); x0b[0] = site + d[0]
    tr2 = run_formation(x0b, G.complete(N), d, 0.15, 300, smax=p.step, fixed=(0,))
    err2 = float(np.max(np.linalg.norm(tr2[-1] - d - (site - d[0] + d[0] - d[0]), axis=1)))
    cen2 = tr2[-1].mean(axis=0)
    return dict(ciclos=k_ok, err_final=float(e[-1]), traj=tr, d=d, cen_lider=cen2, lider=tr2[-1][0], tr2=tr2)


def cobertura(fuerte=True):
    from swarm.mission import SITES, WEIGHTS
    Q, dA, phi, X0 = scenario(); p = AgentParams(); rng = np.random.default_rng(0)
    if fuerte:      # prior informativo: mineral concentrado alrededor de los 6 sitios candidatos
        phi = density_gauss(Q, SITES, [3.0] * len(SITES), WEIGHTS)
    X = X0.copy(); H = [coverage_cost(X, Q, phi, dA)]
    for _ in range(150):
        X, _ = lloyd_step(X, Q, phi, 0.5, p.step); H.append(coverage_cost(X, Q, phi, dA))
    Hr = [coverage_cost(rng.uniform(0, 30, size=(9, 2)), Q, phi, dA) for _ in range(300)]
    cen = (np.arange(3) + 0.5) * 10; Xg = np.array([[a, b] for a in cen for b in cen])
    mono = bool(np.all(np.diff(H) <= 1e-9 * H[0]))
    return dict(H0=H[0], Hf=H[-1], Hgrid=coverage_cost(Xg, Q, phi, dA), Hrand=float(np.mean(Hr)), mono=mono, H=np.array(H))


def evitacion():
    p = AgentParams(); out = {}
    for N in (6, 8, 12):
        ang = np.arange(N) * 2 * np.pi / N; X0 = 8 * np.column_stack([np.cos(ang), np.sin(ang)]) + 15; G_ = 30 - X0
        for sw in (0.0, 0.5):
            tr = go_to(X0, G_, 500, smax=p.step, d_hard=p.d_safe, d_soft=1.2 * p.d_safe, swirl=sw)
            D = np.array([np.linalg.norm(x[:, None] - x[None], axis=2) + np.eye(N) * 1e9 for x in tr]).min(axis=(1, 2))
            dist = np.array([np.linalg.norm(x - G_, axis=1).max() for x in tr])
            out[(N, sw)] = dict(sep_min=float(D.min()), ciclos=int(np.argmax(dist < 0.3)) if (dist < 0.3).any() else -1, D=D, traj=tr)
    return out


def asignacion(N=9, M=6, trials=200, eps_list=(0.5, 0.05, 0.005)):
    rng = np.random.default_rng(7); res = {e: dict(gap=[], rondas=[], cota=0) for e in eps_list}; sub = 0
    for _ in range(trials):
        X = rng.uniform(0, 30, (N, 2)); S = rng.uniform(0, 30, (M, 2)); C = cost_matrix(X, S)
        opt = total_cost(C, hungarian(C))
        for e in eps_list:
            a, _, it = auction(C, e); c = total_cost(C, a)
            res[e]["gap"].append(c - opt); res[e]["rondas"].append(it); res[e]["cota"] += c <= opt + max(N, M) * e + 1e-9
            sub += c < opt - 1e-9
    return dict(res=res, trials=trials, sub=sub)


def transporte(f_max=40.0, dist=5.0):
    p = AgentParams(); pts_all = [[1.0, 0, 0], [-0.5, 0.87, 0], [-0.5, -0.87, 0], [0, 0, 1.0], [0, 0, -1.0], [0.7, 0.7, 0.5]]
    rangos = [wrench_rank(grasp_matrix(pts_all[:k], np.zeros(3))) for k in range(1, 7)]
    masas = [500.0, 5000.0, 50000.0, 200000.0]
    filas = [dict(m=m, F=required_force(m, p.v_mean, p.cycle_time), k_fuerza=int(np.ceil(required_force(m, p.v_mean, p.cycle_time) / f_max)),
                  k=robots_needed(m, p.v_mean, p.cycle_time, f_max), t_fuerza=transport_time(m, 3, f_max, dist), t=transport_time(m, robots_needed(m, p.v_mean, p.cycle_time, f_max), f_max, dist, p.v_mean)) for m in masas]
    col = grasp_matrix([[1.0, 0, 0], [0, 0, 0], [-1.0, 0, 0]], np.zeros(3))
    return dict(rangos=rangos, filas=filas, rango_colineales=wrench_rank(col), t_marcha=dist / p.v_mean, f_max=f_max)


def calcular():
    M = dict(agente=AgentParams())
    M["topo"] = topologias(); M["escala"] = escala_l2(); M["fallos"] = fallos_enlaces(); M["form"] = formacion()
    M["cob"] = cobertura(True); M["cob_debil"] = cobertura(False); M["evi"] = evitacion(); M["asig"] = asignacion(); M["trans"] = transporte()
    M["mis"] = {k: run_mission(fail_cycle=k) for k in (None, 5, 8, 12)}
    return M


if __name__ == "__main__":
    M = calcular(); p = M["agente"]
    print("ciclo", p.cycle_time, "s; v", p.v_mean, "m/s; d_safe", p.d_safe)
    for k, v in M["topo"].items(): print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
    print("escala", M["escala"])
    print("fallos", {k: (round(v["ciclos"], 1), round(v["l2_esp"], 3)) for k, v in M["fallos"].items()})
    f = M["form"]; print("formación ciclos", f["ciclos"], "err", f["err_final"], "centro con líder", f["cen_lider"], f["lider"])
    c = M["cob"]; print("cobertura débil", {k: round(v) for k, v in M["cob_debil"].items() if k in ("H0","Hf","Hgrid","Hrand")}); print("cobertura", {k: (round(v) if k != "mono" and k != "H" else v) for k, v in c.items() if k != "H"})
    for k, v in M["evi"].items(): print("evitación", k, round(v["sep_min"], 2), v["ciclos"])
    a = M["asig"]
    for e, r in a["res"].items(): print("subasta eps", e, "gap medio", round(np.mean(r["gap"]), 3), "max", round(np.max(r["gap"]), 3), "rondas", round(np.mean(r["rondas"])), "cota", r["cota"], "/", a["trials"])
    print("subasta mejor que húngaro:", a["sub"])
    print("transporte", M["trans"])
    for k, o in M["mis"].items(): print("misión", k, o["cA"], o["cC"], o["total_cycles"], round(o["total_hours"], 3), o["sites_done"], round(o["sep_min"], 2), round(o["conn_frac"], 2), o["blocked"], o["fail_ids"])
