"""Cinemática inversa NUMÉRICA por mínimos cuadrados amortiguados (DLS) y su comparación con la analítica.

Iteración (Wampler 1986; Nakamura y Hanafusa 1986):

    e_k   = [p_des - p(q_k);  log(R_des R(q_k)^T)]                  (error de pose, 6x1, marco 0)
    dq_k  = J^T (J J^T + lam^2 I)^-1 e_k  +  k_n (I - J^+ J) grad H(q_k)
    q_k+1 = clip( q_k + dq_k * min(1, dq_max/|dq_k|) )

* `damping="fixed"`    : lam constante.   lam = 0 es la pseudoinversa pura (Newton-Raphson).
* `damping="adaptive"` : lam^2 = lam_max^2 (1 - (s_min/eps)^2) si s_min < eps, y 0 si no (Nakamura-Hanafusa);
                          s_min = menor valor singular de J.
* El término de espacio nulo (opcional) usa el gradiente de Liégeois de `Arm.limit_gradient` para alejarse de
  los topes sin cambiar la pose: es la versión numérica de "elegir psi".

A diferencia de la IK analítica (que enumera hasta 8 soluciones por cada psi), DLS devuelve UNA solución: la que
queda "cuesta abajo" de la semilla q0. `branch_of` identifica a qué rama analítica pertenece.
"""
from __future__ import annotations
import time
import numpy as np
from .transforms import pose_error


def ik_dls(arm, T_des, q0, lam: float = 0.05, damping: str = "fixed", eps: float = 0.08, lam_max: float = 0.15,
           tol_p: float = 1e-6, tol_r: float = 1e-6, max_iter: int = 200, dq_max: float = 0.5,
           clip: bool = True, k_null: float = 0.0, trace: bool = False):
    """Resuelve FK(q) = T_des desde la semilla q0. Devuelve dict(q, ok, iters, err_p, err_r, [hist])."""
    q = np.asarray(q0, float).copy()
    lo, hi = arm.p.q_min, arm.p.q_max
    hist = []
    for it in range(max_iter + 1):
        e = pose_error(T_des, arm.fk(q))
        ep, er = np.linalg.norm(e[:3]), np.linalg.norm(e[3:])
        if trace:
            hist.append((ep, er))
        if ep < tol_p and er < tol_r:
            return dict(q=q, ok=True, iters=it, err_p=ep, err_r=er, hist=hist)
        if it == max_iter:
            break
        J = arm.jacobian(q)
        if damping == "adaptive":
            smin = np.linalg.svd(J, compute_uv=False)[-1]
            l2 = lam_max ** 2 * (1 - (smin / eps) ** 2) if smin < eps else 0.0
        else:
            l2 = lam ** 2
        dq = J.T @ np.linalg.solve(J @ J.T + l2 * np.eye(6) + 1e-12 * np.eye(6), e)
        if k_null:
            dq = dq + k_null * (np.eye(7) - np.linalg.pinv(J) @ J) @ arm.limit_gradient(q)
        n = np.linalg.norm(dq)
        if n > dq_max:
            dq *= dq_max / n
        q = q + dq
        if clip:
            q = np.clip(q, lo, hi)
    return dict(q=q, ok=False, iters=max_iter, err_p=ep, err_r=er, hist=hist)


def ik_dls_multistart(arm, T_des, rng, n_starts: int = 10, **kw):
    """Reinicios aleatorios: devuelve el primer resultado convergido (y cuántos intentos hicieron falta)."""
    for k in range(1, n_starts + 1):
        r = ik_dls(arm, T_des, arm.random_q(rng), **kw)
        if r["ok"]:
            r["starts"] = k
            return r
    r["starts"] = n_starts
    return r


def branch_of(arm, T_des, q, tol: float = 1e-4):
    """Rama analítica (0..7) y distancia de `q` a la solución analítica más cercana con el mismo psi.

    Orden de las 8 ramas de `Arm.ik(only_valid=False)`:  índice = 4*[codo -] + 2*[hombro -] + [muñeca -].
    Si la distancia es < tol, la solución numérica pertenece a la familia analítica (comprobación cruzada).
    """
    psi = arm.arm_angle(q)
    sols = arm.ik(T_des, psi, only_valid=False)
    if not sols:
        return None, np.inf, psi
    d = [np.linalg.norm(s - q) for s in sols]
    i = int(np.argmin(d))
    return (i if d[i] < tol else None), float(d[i]), float(psi)


def compare_random(arm, n: int = 200, seed: int = 0, methods=None, near=np.deg2rad(20)):
    """Compara variantes de DLS con la analítica sobre `n` blancos alcanzables (FK de una q aleatoria válida).

    Para cada variante: tasa de éxito desde semilla aleatoria y desde semilla cercana (q* + ruido), iteraciones
    medias y tiempo medio por llamada. También mide el tiempo de la analítica (una psi, y barrido de 72 psi).
    """
    methods = methods or {"pinv (λ=0)": dict(lam=0.0), "DLS λ=0.01": dict(lam=0.01), "DLS λ=0.05": dict(lam=0.05),
                          "DLS λ=0.2": dict(lam=0.2), "DLS adaptativo": dict(damping="adaptive")}
    rng = np.random.default_rng(seed)
    Qs = [arm.random_q(rng) for _ in range(n)]
    Ts = [arm.fk(q) for q in Qs]
    q0r = [arm.random_q(rng) for _ in range(n)]
    q0n = [np.clip(q + rng.normal(size=7) * near / 1.5, arm.p.q_min, arm.p.q_max) for q in Qs]
    out = {}
    for name, kw in methods.items():
        row = {}
        for tag, q0s in (("aleatoria", q0r), ("cercana", q0n)):
            ok, it, t0, branches, cross = 0, [], time.perf_counter(), [], 0
            for T, q0 in zip(Ts, q0s):
                r = ik_dls(arm, T, q0, **kw)
                if r["ok"]:
                    ok += 1
                    it.append(r["iters"])
                    b, d, _ = branch_of(arm, T, r["q"])
                    branches.append(b if b is not None else -1)
                    cross += b is not None
            dt = (time.perf_counter() - t0) / n
            row[tag] = dict(exito=ok / n, iters=float(np.mean(it)) if it else np.nan, ms=1e3 * dt,
                            en_familia_analitica=cross / max(ok, 1), ramas=branches)
        out[name] = row
    t0 = time.perf_counter()
    for T, q in zip(Ts[:50], Qs[:50]):
        arm.ik(T, arm.arm_angle(q), only_valid=False)
    t_one = (time.perf_counter() - t0) / 50
    t0 = time.perf_counter()
    for T in Ts[:10]:
        arm.ik_sweep(T, 72)
    t_sweep = (time.perf_counter() - t0) / 10
    return dict(methods=out, t_analitica_1psi_ms=1e3 * t_one, t_analitica_barrido72_ms=1e3 * t_sweep, n=n)


def near_singular_targets(arm, deltas, seed: int = 1):
    """Blancos con el codo casi estirado: |SW| = L1 + L2 - delta  (singularidad de codo)."""
    p = arm.p
    rng = np.random.default_rng(seed)
    out = []
    for d in deltas:
        for _ in range(100):
            u = rng.normal(size=3); u /= np.linalg.norm(u)
            if u[2] > 0.3:
                break
        S = np.array([0.0, 0.0, p.dg])
        W = S + (p.L1 + p.L2 - d) * u
        # orientación aleatoria con z7 que deje la muñeca dentro de límites (se busca una que sea alcanzable)
        for _ in range(500):
            R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            R *= np.sign(np.linalg.det(R))
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = W + p.dg * R[:, 2]
            if arm.ik(T, 0.0):
                out.append((d, T))
                break
    return out


def track_dls(arm, poses, q0, **kw):
    """Sigue una lista de poses con DLS arrancando cada una en la solución anterior (continuidad natural)."""
    q, out = np.asarray(q0, float), []
    for T in poses:
        r = ik_dls(arm, T, q, **kw)
        out.append(r)
        q = r["q"]
    return out
