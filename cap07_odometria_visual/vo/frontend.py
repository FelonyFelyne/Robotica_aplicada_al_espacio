"""Frente de visión: asociación de datos, estimación rígida robusta (Kabsch + RANSAC), ICP punto-a-plano e información.

Convención: una estimación T = (R, t) lleva puntos del marco ACTUAL (S_k) al marco PREVIO (S_{k-1}): p_prev = R q_cur + t.
Perturbación por la izquierda: T' = exp(δ)·T con δ = [δt; δθ]; R' = exp(δθ)R, t' = exp(δθ)t + δt.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from .transforms import skew, exp_so3, hom, inv_hom, adjoint, yaw_of

INF = float("inf")


# --------------------------------------------------------------------------------------------- asociación
def match_unguided(Dp, Dc, thr=0.7, ratio=0.8):
    """Vecino más próximo en descriptor, prueba de razón (si ratio no es None), umbral absoluto y coincidencia mutua.

    Devuelve pares (i_prev, j_cur)."""
    if len(Dp) == 0 or len(Dc) == 0:
        return np.zeros((0, 2), int)
    S = np.clip(Dc @ Dp.T, -1, 1)
    dist = np.sqrt(np.maximum(2 - 2 * S, 0))                    # (nc, np)
    j2i = np.argmin(dist, 1)
    d1 = dist[np.arange(len(Dc)), j2i]
    ok = d1 < thr
    if ratio is not None and dist.shape[1] > 1:
        d2 = np.partition(dist, 1, axis=1)[:, 1]
        ok &= d1 < ratio * d2
    i2j = np.argmin(dist, 0)
    ok &= i2j[j2i] == np.arange(len(Dc))
    j = np.where(ok)[0]
    return np.c_[j2i[j], j]


def match_guided(Pp, Dp, sp, Pc, Dc, sc, T_pred, sig_pred=0.08, k_gate=3.0, gate_min=0.3, thr=0.9):
    """Asociación guiada por el movimiento previsto: cada punto actual se proyecta al marco previo con T_pred y solo se
    consideran candidatos dentro de la compuerta k·σ_total; dentro de ella gana el mejor descriptor (coincidencia mutua)."""
    if len(Pp) == 0 or len(Pc) == 0:
        return np.zeros((0, 2), int)
    Qc = Pc @ T_pred[:3, :3].T + T_pred[:3, 3]
    tree = cKDTree(Pp)
    pairs = []
    for j in range(len(Qc)):
        gate = max(gate_min, k_gate * np.sqrt(sig_pred ** 2 + sc[j] ** 2 + 1e-4))
        cand = tree.query_ball_point(Qc[j], gate)
        if not cand:
            continue
        cand = np.array(cand)
        dd = np.sqrt(np.maximum(2 - 2 * Dp[cand] @ Dc[j], 0))
        # los candidatos admitidos además deben cumplir la compuerta con su propia σ
        g2 = np.maximum(gate_min, k_gate * np.sqrt(sig_pred ** 2 + sc[j] ** 2 + sp[cand] ** 2))
        m = (np.linalg.norm(Pp[cand] - Qc[j], axis=1) < g2) & (dd < thr)
        if m.any():
            c2, d2 = cand[m], dd[m]
            b = np.argmin(d2)
            pairs.append((c2[b], j, d2[b]))
    if not pairs:
        return np.zeros((0, 2), int)
    pairs = np.array(pairs)
    # unicidad: si dos puntos actuales eligen el mismo previo, se queda el de mejor descriptor
    order = np.argsort(pairs[:, 2])
    used, out = set(), []
    for r in order:
        i = int(pairs[r, 0])
        if i not in used:
            used.add(i)
            out.append((i, int(pairs[r, 1])))
    return np.array(out, int)


# --------------------------------------------------------------------------------------------- ajuste rígido
def kabsch(P, Q, w=None):
    """Mínimos cuadrados ponderados: P ≈ R Q + t."""
    if w is None:
        w = np.ones(len(P))
    w = w / w.sum()
    mp, mq = (w[:, None] * P).sum(0), (w[:, None] * Q).sum(0)
    H = ((Q - mq) * w[:, None]).T @ (P - mp)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, mp - R @ mq


def rigid_ransac(P, Q, sig_p, sig_q, rng, iters=150, k=3.0, min_inl=8, thr_min=0.08, prior=None):
    """RANSAC de 3 puntos sobre pares (P_i, Q_i). `sig_*` son σ isótropas por punto. Devuelve (T, inliers) o (None, [])."""
    n = len(P)
    if n < 4:
        return None, np.zeros(0, int)
    s2 = sig_p ** 2 + sig_q ** 2
    thr = np.maximum(thr_min, k * np.sqrt(s2))
    best, best_in = None, np.zeros(0, int)
    for _ in range(iters):
        s = rng.choice(n, 3, replace=False)
        A = P[s]
        if np.linalg.norm(np.cross(A[1] - A[0], A[2] - A[0])) < 0.05:      # muestra casi colineal
            continue
        R, t = kabsch(P[s], Q[s])
        r = np.linalg.norm(Q @ R.T + t - P, axis=1)
        inl = np.where(r < thr)[0]
        if len(inl) > len(best_in):
            best, best_in = (R, t), inl
            if len(inl) > 0.9 * n:
                break
    if best is None or len(best_in) < min_inl:
        return None, np.zeros(0, int)
    for _ in range(3):                                                       # refinamiento ponderado
        R, t = kabsch(P[best_in], Q[best_in], 1.0 / s2[best_in])
        r = np.linalg.norm(Q @ R.T + t - P, axis=1)
        inl = np.where(r < thr)[0]
        if len(inl) < min_inl:
            return None, np.zeros(0, int)
        best_in = inl
    R, t = kabsch(P[best_in], Q[best_in], 1.0 / s2[best_in])
    return hom(R, t), best_in


def info_points(P, sig):
    """Información 6×6 ([δt; δθ], perturbación por la izquierda) de un ajuste de puntos: Σ JᵀJ/σ², J = [−I, [m]×]."""
    L = np.zeros((6, 6))
    for m, s in zip(P, sig):
        J = np.hstack([-np.eye(3), skew(m)])
        L += J.T @ J / s ** 2
    return L


# --------------------------------------------------------------------------------------------- VO estéreo
def stereo_vo_step(obs_p, obs_c, T_pred, rng, guided=True, ratio=0.8, sig_pred=0.08, min_inl=8, iters=150):
    """Un paso de odometría visual estéreo entre dos cuadros. Devuelve dict con T (c→p), inliers, información y diagnóstico."""
    out = dict(ok=False, T=None, n_match=0, n_inl=0, n_corr=0, prec=np.nan, info=None)
    if obs_p["n"] < 4 or obs_c["n"] < 4:
        return out
    if guided:
        pr = match_guided(obs_p["P"], obs_p["desc"], obs_p["sig"], obs_c["P"], obs_c["desc"], obs_c["sig"], T_pred, sig_pred)
    else:
        pr = match_unguided(obs_p["desc"], obs_c["desc"], ratio=ratio)
    out["n_match"] = len(pr)
    if len(pr) < min_inl:
        return out
    Pp, Qc = obs_p["P"][pr[:, 0]], obs_c["P"][pr[:, 1]]
    sp, sc = obs_p["sig"][pr[:, 0]], obs_c["sig"][pr[:, 1]]
    corr = obs_p["idx"][pr[:, 0]] == obs_c["idx"][pr[:, 1]]
    out["prec"] = float(corr.mean())
    T, inl = rigid_ransac(Pp, Qc, sp, sc, rng, iters=iters, min_inl=min_inl)
    if T is None:
        return out
    out.update(ok=True, T=T, n_inl=len(inl), n_corr=int(corr[inl].sum()))
    s2 = np.sqrt(sp[inl] ** 2 + sc[inl] ** 2)
    out["info"] = info_points(Pp[inl], s2) + 1e-9 * np.eye(6)
    out["pairs"] = pr[inl]
    return out


# --------------------------------------------------------------------------------------------- ICP punto-a-plano
def icp_step(scan_p, scan_c, T0, iters=10, max_corr=0.5, sig_plane=0.008, neff=4.0, damping=1e-3, n_max=700, rng=None):
    """ICP punto-a-plano de scan_c sobre scan_p (normales del previo), partiendo de T0 (c→p).

    Devuelve dict(T, info 6×6, eigs de la parte (tx, ty, θz) normalizada, n_corr, rms). La información se divide por el
    número efectivo de muestras independientes `neff` (los puntos de una misma superficie están correlacionados)."""
    out = dict(ok=False, T=T0, info=None, n_corr=0, rms=np.nan, eig=np.zeros(3))
    Pp, Np, Pc = scan_p["P"], scan_p["N"], scan_c["P"]
    if len(Pp) < 30 or len(Pc) < 30:
        return out
    if len(Pc) > n_max:
        sel = (rng or np.random.default_rng(0)).choice(len(Pc), n_max, replace=False)
        Pc = Pc[sel]
    tree = cKDTree(Pp)
    R, t = T0[:3, :3].copy(), T0[:3, 3].copy()
    Hs = None
    for _ in range(iters):
        X = Pc @ R.T + t
        d, j = tree.query(X)
        m = d < max_corr
        if m.sum() < 30:
            return out
        n = Np[j[m]]
        r = (n * (X[m] - Pp[j[m]])).sum(1)
        # Huber ligero
        w = np.where(np.abs(r) < 0.05, 1.0, 0.05 / np.abs(r))
        J = np.hstack([n, np.cross(X[m], n)])                      # d r = nᵀδt + (X×n)ᵀδθ
        H = (J * w[:, None]).T @ J
        g = (J * w[:, None]).T @ r
        dlt = -np.linalg.solve(H + damping * np.trace(H) / 6 * np.eye(6) + 1e-9 * np.eye(6), g)
        dt, dth = dlt[:3], dlt[3:]
        Rn = exp_so3(dth)
        R, t = Rn @ R, Rn @ t + dt
        Hs = J.T @ J
        if np.linalg.norm(dlt) < 1e-5:
            break
    X = Pc @ R.T + t
    d, j = tree.query(X)
    m = d < max_corr
    n = Np[j[m]]
    r = (n * (X[m] - Pp[j[m]])).sum(1)
    J = np.hstack([n, np.cross(X[m], n)])
    Lam = J.T @ J / (sig_plane ** 2 * neff)
    out.update(ok=True, T=hom(R, t), info=Lam + 1e-9 * np.eye(6), n_corr=int(m.sum()), rms=float(np.sqrt(np.mean(r ** 2))))
    Hn = (J.T @ J)[np.ix_([0, 1, 5], [0, 1, 5])] / max(m.sum(), 1)
    out["eig"] = np.linalg.eigvalsh(Hn)
    return out


# --------------------------------------------------------------------------------------------- información → incremento plano
def to_planar_info(Lam_S, T_BS, dxy_psi, Lam_floor=1e-6):
    """Información de un ajuste en el marco del sensor (6×6, [δt;δθ]) → información del incremento (Δx, Δy, Δψ) del cuerpo.

    1) cambio de marco: δ_B = Ad(T_BS)·δ_S ⇒ Λ_B = Ad⁻ᵀ Λ_S Ad⁻¹;
    2) se eliminan z, balanceo y cabeceo con el complemento de Schur (la inclinación se conoce por el IMU);
    3) se pasa de coordenadas de perturbación a coordenadas del incremento: Λ_Δ = M⁻ᵀ Λ M⁻¹, M = [[1,0,−Δy],[0,1,Δx],[0,0,1]]."""
    Ad = adjoint(T_BS)
    Ai = np.linalg.inv(Ad)
    L = Ai.T @ Lam_S @ Ai
    a, b = [0, 1, 5], [2, 3, 4]
    Lbb = L[np.ix_(b, b)] + Lam_floor * np.eye(3)
    La = L[np.ix_(a, a)] - L[np.ix_(a, b)] @ np.linalg.solve(Lbb, L[np.ix_(b, a)])
    dx, dy, _ = dxy_psi
    M = np.array([[1, 0, -dy], [0, 1, dx], [0, 0, 1.0]])
    Mi = np.linalg.inv(M)
    return Mi.T @ La @ Mi


def planar_increment(T_BB, roll0, pitch0, roll1, pitch1):
    """Incremento plano (Δx, Δy, Δψ) a partir del movimiento 6D T_BB (B_{k-1}→B_k) y la inclinación conocida (IMU)."""
    from .transforms import rpy_to_R
    R0, R1 = rpy_to_R(roll0, pitch0, 0.0), rpy_to_R(roll1, pitch1, 0.0)
    p = R0 @ T_BB[:3, 3]
    Rz = R0 @ T_BB[:3, :3] @ R1.T
    return np.array([p[0], p[1], yaw_of(Rz)])
