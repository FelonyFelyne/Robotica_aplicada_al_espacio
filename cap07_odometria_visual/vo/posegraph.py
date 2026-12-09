"""Grafo de poses SE(2): optimización de Gauss-Newton densa con núcleo robusto DCS y compuerta χ² para cierres de lazo."""
from __future__ import annotations
import numpy as np
from .transforms import wrap, se2_rel
from .fusion import integrate, CHI2_2_99

POLICIES = ("sin_cierres", "ingenuo", "compuerta", "dcs", "compuerta+dcs")


def _res_jac(pi, pj, d):
    """Residuo e = [Rᵢᵀ(pⱼ−pᵢ) − Δ_xy ; wrap(ψⱼ−ψᵢ−Δψ)] y sus jacobianos respecto a pi y pj."""
    c, s = np.cos(pi[2]), np.sin(pi[2])
    dp = pj[:2] - pi[:2]
    R_T = np.array([[c, s], [-s, c]])
    e = np.r_[R_T @ dp - d[:2], wrap(pj[2] - pi[2] - d[2])]
    dR_T_dpsi = np.array([[-s, c], [-c, -s]])
    Ji = np.zeros((3, 3)); Jj = np.zeros((3, 3))
    Ji[:2, :2] = -R_T
    Ji[:2, 2] = dR_T_dpsi @ dp
    Ji[2, 2] = -1
    Jj[:2, :2] = R_T
    Jj[2, 2] = 1
    return e, Ji, Jj


def optimize(poses, edges, robust=False, iters=15, phi=1.0):
    """poses: (N,3). edges: lista de dict(i, j, d, Sig, loop: bool). Fija el nodo 0. Devuelve (poses, info).

    Con `robust`, los cierres de lazo se ponderan con el escalón DCS s = min(1, 2Φ/(Φ+χ²)) (peso s² sobre la información)."""
    X = np.array(poses, float).copy()
    n = len(X)
    Linv = [np.linalg.inv(e["Sig"] + 1e-12 * np.eye(3)) for e in edges]
    w = np.ones(len(edges))
    for it in range(iters):
        H = np.zeros((3 * n, 3 * n)); g = np.zeros(3 * n)
        chi = 0.0
        for k, e in enumerate(edges):
            i, j = e["i"], e["j"]
            r, Ji, Jj = _res_jac(X[i], X[j], e["d"])
            L = Linv[k]
            c2 = float(r @ L @ r)
            if robust and e.get("loop"):
                w[k] = min(1.0, 2 * phi / (phi + c2)) ** 2
            Lw = w[k] * L
            si, sj = slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
            H[si, si] += Ji.T @ Lw @ Ji; H[sj, sj] += Jj.T @ Lw @ Jj
            H[si, sj] += Ji.T @ Lw @ Jj; H[sj, si] += Jj.T @ Lw @ Ji
            g[si] += Ji.T @ Lw @ r; g[sj] += Jj.T @ Lw @ r
            chi += w[k] * c2
        H[:3, :3] += 1e6 * np.eye(3)
        dx = -np.linalg.solve(H + 1e-9 * np.eye(3 * n), g)
        X += dx.reshape(n, 3)
        X[:, 2] = wrap(X[:, 2])
        if np.abs(dx).max() < 1e-7:
            break
    return X, dict(chi2=chi, iters=it + 1, weights=w)


def chain_cov(rel_edges, i, j):
    """Posición relativa prevista (en el marco de i) y covarianza al componer las aristas de odometría i→j."""
    p, P = np.zeros(3), np.zeros((3, 3))
    for k in range(i, j):
        e = rel_edges[k]
        p, P = integrate(p, P, e["d"], e["Sig"])
    return p, P


def loop_gate(rel_edges, loop):
    """χ² (2 gl) de la posición relativa del cierre frente a la prevista por la odometría. Devuelve (χ², aceptado)."""
    p, P = chain_cov(rel_edges, loop["i"], loop["j"])
    nu = loop["d"][:2] - p[:2]
    S = P[:2, :2] + loop["Sig"][:2, :2]
    c2 = float(nu @ np.linalg.solve(S + 1e-12 * np.eye(2), nu))
    return c2, c2 < CHI2_2_99


def solve_policy(res, policy, phi=100.0, iters=30):
    """Aplica una política de cierres de lazo a los candidatos de una corrida y devuelve las poses clave optimizadas y el recuento.

    policy ∈ POLICIES. Devuelve dict(poses, accepted (lista de índices), tp, fp)."""
    kf = res["kf_poses"]
    rel = res["kf_edges"]
    loops = res["loops"]
    acc = []
    for a, lp in enumerate(loops):
        if policy == "sin_cierres":
            continue
        if policy in ("compuerta", "compuerta+dcs"):
            c2, ok = loop_gate(rel, lp)
            if not ok:
                continue
        acc.append(a)
    edges = [dict(e, loop=False) for e in rel] + [dict(loops[a], loop=True) for a in acc]
    X, info = optimize(kf, edges, robust=policy in ("dcs", "compuerta+dcs"), phi=phi, iters=iters)
    tp = sum(1 for a in acc if loops[a]["true"])
    return dict(poses=X, accepted=acc, tp=tp, fp=len(acc) - tp, info=info)


def ate(est, truth):
    d = est[:, :2] - truth[:, :2]
    return float(np.sqrt(np.mean((d ** 2).sum(1))))
