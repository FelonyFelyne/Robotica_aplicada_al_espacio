"""Misión integrada: despliegue (cobertura) -> asignación -> tránsito con evitación -> perforación, con fallos."""
from __future__ import annotations
import numpy as np
from .agent import AgentParams
from .coverage import make_grid, density_gauss, lloyd_step, coverage_cost
from .allocation import cost_matrix, hungarian, auction, total_cost
from .avoidance import go_to
from .graphs import adjacency_disc, lambda2

SITES = np.array([[8.0, 22.0], [20.0, 24.0], [25.0, 12.0], [12.0, 10.0], [22.0, 4.0], [5.0, 14.0]])
WEIGHTS = np.array([1.0, 0.8, 1.2, 0.7, 0.9, 0.6])


def scenario(N: int = 9, side: float = 30.0, n: int = 60):
    Q, dA = make_grid(side, n)
    # densidad de EXPLORACIÓN: casi uniforme con un sesgo suave (estudio orbital previo); los sitios de perforación
    # sólo se conocen después de explorar (se revelan al terminar la fase A)
    phi = density_gauss(Q, [(10.0, 18.0), (22.0, 8.0)], [9.0, 9.0], [0.5, 0.6], base=0.3)
    X0 = np.array([[1.5 + 2.5 * i, 1.5 + 2.5 * j] for j in range(3) for i in range(3)], float)[:N]
    return Q, dA, phi, X0


def min_separation(traj):
    m = np.inf
    for X in traj:
        D = np.linalg.norm(X[:, None] - X[None], axis=2) + np.eye(len(X)) * 1e9
        m = min(m, D.min())
    return float(m)


def run_mission(fail_cycle: int | None = 40, n_fail: int = 2, params: AgentParams | None = None, seed: int = 0,
                max_transit: int = 600):
    p = params or AgentParams()
    Q, dA, phi, X0 = scenario()
    out = dict(params=p, Q=Q, phi=phi, sites=SITES)
    # ---- fase A: despliegue por cobertura (Lloyd con paso de marcha)
    X = X0.copy(); trajA = [X.copy()]; H = [coverage_cost(X, Q, phi, dA)]
    for k in range(400):                      # hasta que el coste deje de bajar (< 0,1 % en 5 ciclos) o 400 ciclos
        X, _ = lloyd_step(X, Q, phi, gain=0.5, smax=p.step)
        trajA.append(X.copy()); H.append(coverage_cost(X, Q, phi, dA))
        if k >= 5 and (H[-6] - H[-1]) / H[-6] < 1e-3:
            break
    trajA = np.array(trajA); H = np.array(H)
    out.update(trajA=trajA, H=H, cA=len(trajA) - 1)
    XA = trajA[-1]
    # ---- fase B: asignación
    C = cost_matrix(XA, SITES)
    aH = hungarian(C); aA, price, rounds = auction(C, eps=0.01)
    out.update(C=C, aH=aH, aA=aA, costH=total_cost(C, aH), costA=total_cost(C, aA), auction_rounds=rounds)
    # ---- fase C: tránsito con evitación (y fallo opcional)
    N = len(XA); active = np.ones(N, bool); assign = aA.copy()
    X = XA.copy(); trajC = [X.copy()]; conn = []; fail_ids = []; blocked = []; reassigned = False; arrived_at = None
    for k in range(max_transit):
        G = np.array([SITES[assign[i]] if assign[i] >= 0 else X[i] for i in range(N)])
        step = go_to(X, G, 1, smax=p.step, active=active, d_hard=p.d_safe, d_soft=1.2 * p.d_safe)
        X = step[-1]; trajC.append(X.copy())
        conn.append(lambda2(adjacency_disc(X[active], p.comm_range)) > 1e-9)
        if fail_cycle is not None and k + 1 == fail_cycle and not reassigned:
            movers = [i for i in range(N) if assign[i] >= 0]
            movers.sort(key=lambda i: -np.linalg.norm(X[i] - SITES[assign[i]]))     # fallan los que van más lejos del sitio
            fail_ids = list(movers[:n_fail])
            active[fail_ids] = False
            alive = np.where(active)[0]
            free = [j for j in range(len(SITES)) if all(np.linalg.norm(SITES[j] - X[f]) > p.d_safe for f in fail_ids)]
            blocked = [j for j in range(len(SITES)) if j not in free]
            Cc = cost_matrix(X[alive], SITES[free])
            ah = hungarian(Cc); new = -np.ones(N, int)
            for a_i, j in zip(alive, ah):
                new[a_i] = free[j] if j >= 0 else -1
            assign = new; reassigned = True
        done = all(np.linalg.norm(X[i] - SITES[assign[i]]) < 0.25 for i in range(N) if assign[i] >= 0 and active[i])
        if done and (fail_cycle is None or reassigned):
            arrived_at = k + 1; break
    trajC = np.array(trajC)
    out.update(trajC=trajC, cC=len(trajC) - 1, fail_ids=fail_ids, blocked=blocked if fail_cycle is not None else [], assign_final=assign, active=active, arrived=arrived_at is not None,
               conn_frac=float(np.mean(conn)) if conn else 1.0, sep_min=min_separation(trajC))
    # ---- fase D: trabajo anclado
    out["cD"] = p.work_cycles
    out["total_cycles"] = out["cA"] + out["cC"] + out["cD"]
    out["total_hours"] = out["total_cycles"] * p.cycle_time / 3600.0
    out["sites_done"] = int(sum(1 for i in range(N) if assign[i] >= 0 and active[i]))
    return out
