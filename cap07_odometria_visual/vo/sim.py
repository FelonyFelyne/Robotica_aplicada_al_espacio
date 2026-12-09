"""Simulación de un rover que recorre una trayectoria cerrada estimando su pose sin GPS."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
import numpy as np
from .transforms import se2_rel, wrap, rpy_to_R, inv_hom, hom, rot_z
from .terrain import Terrain, make_spec
from .sensors import Stereo, DepthSensor, WheelGyro, body_pose, T_BS, StereoCfg, DepthCfg
from .frontend import (stereo_vo_step, icp_step, to_planar_info, planar_increment, match_unguided, rigid_ransac)
from .fusion import fuse_increments, integrate, nees

MODES = ("odom", "vo", "icp", "fusion", "vo_solo")
ISO_VO = (0.02, 0.003)        # σ (m, rad) de la covarianza fija que ignora la geometría (VO)
ISO_ICP = (0.03, 0.004)       # idem (ICP)


@dataclass
class SimCfg:
    terrain: str = "rocoso"
    seed: int = 0
    mode: str = "fusion"
    guided: bool = True
    ratio: float | None = 0.8
    degen_aware: bool = True
    gate: bool = True
    loops: bool = False
    step: float = 0.45
    laps: float = 1.7
    path: str = "lazo"          # 'lazo' (rectángulo redondeado) | 'carriles' (barrido de cobertura)
    icp_neff: float = 4.0
    kf_dist: float = 2.0
    min_inl: int = 8
    overrides: dict = field(default_factory=dict)       # sobreescribe campos de TerrainSpec
    stereo: StereoCfg | None = None
    depth: DepthCfg | None = None
    loop_gap: int = 15
    loop_min_inl: int = 12
    loop_topk: int = 12
    map_scans: int = 1          # el ICP se alinea contra un mapa local de los últimos M escaneos


def make_lanes(step=0.45, length=30.0, spacing=2.4, nlanes=4, redo=20.0):
    """Barrido de cobertura (segadora): carriles paralelos con giros en U, regreso por el borde y repetición parcial del primer carril."""
    r = spacing / 2
    hx = length / 2
    y0 = -(nlanes - 1) * spacing / 2
    pts = []
    def line(p0, p1):
        L = np.hypot(*(np.array(p1) - p0)); return np.linspace(p0, p1, max(2, int(L / 0.02)))
    def arc(c, a0, a1):
        t = np.linspace(np.deg2rad(a0), np.deg2rad(a1), max(2, int(r * abs(np.deg2rad(a1 - a0)) / 0.02)))
        return np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]
    for k in range(nlanes):
        y = y0 + k * spacing
        if k % 2 == 0:
            pts.append(line((-hx, y), (hx, y)))
            if k < nlanes - 1: pts.append(arc((hx, y + r), -90, 90))
        else:
            pts.append(line((hx, y), (-hx, y)))
            if k < nlanes - 1: pts.append(arc((-hx, y + r), 270, 90))
    ylast = y0 + (nlanes - 1) * spacing
    if nlanes % 2 == 0:                       # termina en x = -hx: baja por el borde izquierdo y repite el primer carril
        pts.append(arc((-hx, ylast - r), 90, 180)); pts.append(line((-hx - r, ylast - r), (-hx - r, y0 + r)))
        pts.append(arc((-hx, y0 + r), 180, 270)); pts.append(line((-hx, y0), (-hx + redo, y0)))
    P = np.vstack(pts)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.arange(0, seg[-1] - 0.06, step)
    x, y = np.interp(s, seg, P[:, 0]), np.interp(s, seg, P[:, 1])
    x2, y2 = np.interp(s + 0.05, seg, P[:, 0]), np.interp(s + 0.05, seg, P[:, 1])
    return np.c_[x, y, np.unwrap(np.arctan2(y2 - y, x2 - x))]


def make_path(step=0.45, laps=1.7, a=30.0, b=20.0, r=4.0):
    """Rectángulo redondeado a×b (sentido antihorario) recorrido `laps` vueltas; devuelve (N,3) con (x, y, ψ)."""
    segs = []
    def line(p0, p1):
        L = np.hypot(*(np.array(p1) - p0)); n = max(2, int(L / 0.02))
        return np.linspace(p0, p1, n)
    def arc(c, a0, a1):
        t = np.linspace(np.deg2rad(a0), np.deg2rad(a1), max(2, int(r * abs(np.deg2rad(a1 - a0)) / 0.02)))
        return np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]
    hx, hy = a / 2, b / 2
    pts = [line((0, -hy), (hx - r, -hy)), arc((hx - r, -hy + r), -90, 0), line((hx, -hy + r), (hx, hy - r)),
           arc((hx - r, hy - r), 0, 90), line((hx - r, hy), (-hx + r, hy)), arc((-hx + r, hy - r), 90, 180),
           line((-hx, hy - r), (-hx, -hy + r)), arc((-hx + r, -hy + r), 180, 270), line((-hx + r, -hy), (0, -hy))]
    loop = np.vstack(pts)
    P = np.vstack([loop] * int(np.ceil(laps)))
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    total = laps * seg[len(loop) - 1] * 1.0
    total = min(total, seg[-1])
    s = np.arange(0, total, step)
    x, y = np.interp(s, seg, P[:, 0]), np.interp(s, seg, P[:, 1])
    s2 = s + 0.05
    x2, y2 = np.interp(s2, seg, P[:, 0]), np.interp(s2, seg, P[:, 1])
    yaw = np.unwrap(np.arctan2(y2 - y, x2 - x))
    return np.c_[x, y, yaw]


def _pred_T(d, tilt0, tilt1):
    """T_pred (S_k → S_{k-1}) a partir de un incremento plano d y la inclinación (roll, pitch) en ambos instantes."""
    R0, R1 = rpy_to_R(tilt0[0], tilt0[1], 0.0), rpy_to_R(tilt1[0], tilt1[1], 0.0)
    dz = -d[0] * np.tan(tilt0[1]) + d[1] * np.tan(tilt0[0])
    Tbb = hom(R0.T @ rot_z(d[2]) @ R1, R0.T @ np.array([d[0], d[1], dz]))
    return inv_hom(T_BS) @ Tbb @ T_BS


def _iso(sig_t, sig_th):
    return np.diag([1 / sig_t ** 2, 1 / sig_t ** 2, 1 / sig_th ** 2])


def run(cfg: SimCfg):
    spec = make_spec(cfg.terrain, **cfg.overrides)
    terr = Terrain(spec, cfg.seed)
    rng_o, rng_v = np.random.default_rng(1000 + cfg.seed), np.random.default_rng(2000 + cfg.seed)
    wg = WheelGyro(spec, rng_o)
    st, ds = Stereo(cfg.stereo), DepthSensor(cfg.depth)
    path = make_path(cfg.step, cfg.laps) if cfg.path == "lazo" else make_lanes(cfg.step)
    n = len(path)
    use_vo = cfg.mode in ("vo", "fusion", "vo_solo") or cfg.loops
    use_icp = cfg.mode in ("icp", "fusion")
    est = np.zeros((n, 3)); est[0] = path[0]
    P = np.zeros((n, 3, 3))
    ne = np.full(n, np.nan)
    diag = {k: np.full(n, np.nan) for k in ("n_match", "n_inl", "prec", "vo_ok", "icp_ok", "eig_min", "eig_max", "rej", "t_ms",
                                            "vo_err", "icp_err", "n_vis")}
    tilt = np.zeros((n, 2))
    prev_obs = prev_scan = None
    hist = []
    T_prev_est = None
    # llaves
    kf_idx, kf_est, kf_obs, kf_truth, kf_tilt, kf_edges = [], [], [], [], [], []
    acc_p, acc_P = np.zeros(3), np.zeros((3, 3))
    loops = []
    for k in range(n):
        Tb, roll, pitch = body_pose(terr, path[k, 0], path[k, 1], path[k, 2])
        tilt[k] = (roll, pitch)
        t0 = time.perf_counter()
        T_WS = Tb @ T_BS
        obs = st.observe(terr, T_WS, rng_v) if use_vo else None
        scan = ds.scan(terr, T_WS, rng_v) if use_icp else None
        if k > 0:
            d_true = se2_rel(path[k - 1], path[k])
            d_w, Sig_w = wg.measure(d_true)
            Tp = _pred_T(d_w, tilt[k - 1], tilt[k])
            meas = []
            D_vo = None
            if use_vo and cfg.mode in ("vo", "fusion", "vo_solo"):
                r = stereo_vo_step(prev_obs, obs, Tp, rng_v, guided=cfg.guided, ratio=cfg.ratio, min_inl=cfg.min_inl)
                diag["n_match"][k], diag["n_inl"][k], diag["prec"][k] = r["n_match"], r["n_inl"], r["prec"]
                diag["vo_ok"][k] = float(r["ok"])
                if r["ok"]:
                    Tbb = T_BS @ r["T"] @ inv_hom(T_BS)
                    D_vo = planar_increment(Tbb, *tilt[k - 1], *tilt[k])
                    L = to_planar_info(r["info"], T_BS, D_vo) if cfg.degen_aware else _iso(*ISO_VO)
                    meas.append((D_vo, L))
                    diag["vo_err"][k] = np.linalg.norm(D_vo[:2] - d_true[:2])
            if use_icp:
                T0 = r["T"] if (cfg.mode == "fusion" and use_vo and r["ok"]) else Tp
                tgt = dict(P=np.vstack([h["P"] for h in hist]), N=np.vstack([h["N"] for h in hist])) if hist else prev_scan
                ri = icp_step(tgt, scan, T0, rng=rng_v, neff=cfg.icp_neff)
                diag["icp_ok"][k] = float(ri["ok"])
                if ri["ok"]:
                    Tbb = T_BS @ ri["T"] @ inv_hom(T_BS)
                    D_i = planar_increment(Tbb, *tilt[k - 1], *tilt[k])
                    L = to_planar_info(ri["info"], T_BS, D_i) if cfg.degen_aware else _iso(*ISO_ICP)
                    meas.append((D_i, L))
                    diag["eig_min"][k], diag["eig_max"][k] = ri["eig"][0], ri["eig"][-1]
                    diag["icp_err"][k] = np.linalg.norm(D_i[:2] - d_true[:2])
            if cfg.mode == "odom":
                d, Sig, rej = d_w, Sig_w, 0
            else:
                d, Sig, rej = fuse_increments(d_w, Sig_w, meas, gate=cfg.gate, use_wheel=(cfg.mode != "vo_solo"))
            diag["rej"][k] = rej
            est[k], P[k] = integrate(est[k - 1], P[k - 1], d, Sig)
            if use_icp:                      # el mapa local pasa del marco S_{k-1} al S_k con el incremento fusionado
                Ti = inv_hom(_pred_T(d, tilt[k - 1], tilt[k]))
                hist = [dict(P=h["P"] @ Ti[:3, :3].T + Ti[:3, 3], N=h["N"] @ Ti[:3, :3].T) for h in hist]
            acc_p, acc_P = integrate(acc_p, acc_P, d, Sig)
        else:
            est[0] = path[0]
        diag["t_ms"][k] = (time.perf_counter() - t0) * 1e3
        ne[k] = nees(est[k], path[k], P[k]) if k > 0 else np.nan
        prev_obs, prev_scan = obs, scan
        if use_icp:
            hist.append(dict(P=scan["P"], N=scan["N"]))
            hist = hist[-cfg.map_scans:]
        diag["n_vis"][k] = obs["n"] if obs is not None else np.nan
        # llaves y cierres de lazo
        if cfg.loops and obs is not None:
            new_kf = (not kf_idx) or np.hypot(*(est[k, :2] - kf_est[-1][:2])) >= cfg.kf_dist
            if new_kf:
                if kf_idx:
                    kf_edges.append(dict(i=len(kf_idx) - 1, j=len(kf_idx), d=acc_p.copy(), Sig=acc_P + 1e-9 * np.eye(3)))
                    acc_p, acc_P = np.zeros(3), np.zeros((3, 3))
                m = len(kf_idx)
                if m >= cfg.loop_gap and obs["n"] >= cfg.loop_min_inl:
                    cands = []
                    for j in range(0, m - cfg.loop_gap + 1):
                        pr = match_unguided(kf_obs[j]["desc"], obs["desc"], thr=0.6, ratio=None)
                        cands.append((len(pr), j, pr))
                    cands.sort(key=lambda c: -c[0])
                    for cnt, j, pr in cands[:cfg.loop_topk]:
                        if cnt < cfg.loop_min_inl:
                            continue
                        o_j = kf_obs[j]
                        T, inl = rigid_ransac(o_j["P"][pr[:, 0]], obs["P"][pr[:, 1]], o_j["sig"][pr[:, 0]], obs["sig"][pr[:, 1]],
                                              rng_v, iters=250, min_inl=cfg.loop_min_inl)
                        if T is None:
                            continue
                        Tbb = T_BS @ T @ inv_hom(T_BS)
                        D = planar_increment(Tbb, *kf_tilt[j], *tilt[k])
                        from .frontend import info_points
                        sp, sq = o_j["sig"][pr[inl, 0]], obs["sig"][pr[inl, 1]]
                        Lam = info_points(o_j["P"][pr[inl, 0]], np.sqrt(sp ** 2 + sq ** 2)) + 1e-9 * np.eye(6)
                        Lp = to_planar_info(Lam, T_BS, D)
                        tr = se2_rel(kf_truth[j], path[k])
                        err = np.r_[np.linalg.norm(D[:2] - tr[:2]), abs(wrap(D[2] - tr[2]))]
                        loops.append(dict(i=j, j=m, d=D, Sig=np.linalg.inv(Lp + 1e-9 * np.eye(3)), n_inl=len(inl),
                                          true=bool(err[0] < 0.5 and err[1] < 0.1), err=float(err[0])))
                kf_idx.append(k); kf_est.append(est[k].copy()); kf_obs.append(obs)
                kf_truth.append(path[k].copy()); kf_tilt.append(tilt[k].copy())
    res = dict(cfg=cfg, est=est, truth=path, P=P, nees=ne, diag=diag, terr=terr, tilt=tilt)
    if cfg.loops:
        res.update(kf_idx=np.array(kf_idx), kf_poses=np.array(kf_est), kf_truth=np.array(kf_truth), kf_edges=kf_edges, loops=loops)
    res["metrics"] = metrics(res)
    return res


def metrics(res):
    est, tru = res["est"], res["truth"]
    e = est[:, :2] - tru[:, :2]
    err = np.linalg.norm(e, axis=1)
    L = float(np.sum(np.linalg.norm(np.diff(tru[:, :2], axis=0), axis=1)))
    d = res["diag"]
    m = 10      # RPE sobre ventanas de 10 cuadros (~4.5 m)
    rpe = []
    for k in range(m, len(est)):
        a = se2_rel(est[k - m], est[k]); b = se2_rel(tru[k - m], tru[k])
        rpe.append(np.linalg.norm(a[:2] - b[:2]))
    out = dict(ate=float(np.sqrt(np.mean(err ** 2))), final=float(err[-1]), dist=L, drift_pct=float(100 * err[-1] / L),
               rpe=float(np.mean(rpe)), yaw_err_deg=float(np.rad2deg(abs(wrap(est[-1, 2] - tru[-1, 2])))),
               nees=float(np.nanmean(res["nees"])), t_ms=float(np.nanmean(d["t_ms"])))
    if np.isfinite(d["vo_ok"]).any():
        out["vo_fail"] = float(1 - np.nanmean(d["vo_ok"]))
        pv, ni = d["prec"][np.isfinite(d["prec"])], d["n_inl"][d["vo_ok"] == 1]
        out["prec"] = float(pv.mean()) if len(pv) else float("nan")
        out["n_inl"] = float(ni.mean()) if len(ni) else float("nan")
    return out
