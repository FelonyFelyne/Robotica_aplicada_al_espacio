"""Calcula las cifras que se citan en el capítulo (Tabla 3 y texto). Uso: python scripts/metricas.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rt3 import RobotRT3, Leg, hom, wrap, log_so3, exp_so3
from rt3.gait import crawl_cycle, max_step
from rt3.dynamics import FreeFloating
from rt3.topology import numeric_mobility
from rt3.contacts import grasp_matrix, distribute_forces, cone_margin, wrench_rank, optimize_grip, pyramid_margin
from rt3.newton_euler import LegNE, AnchoredDynamics
from rt3.ik_numeric import ik_dls
import time


def _dls(R, L):
    out = {}
    rng = np.random.default_rng(0); q_ref = R.q_nom[0]; N = 2000
    for lbl, sd in (("nom", None), ("pert", 25)):
        ok = 0; its = []
        for _ in range(N):
            q = L.random_q(rng); p = L.foot(q)
            q0 = q_ref if sd is None else np.clip(q + rng.normal(size=3) * np.deg2rad(sd), L.p.q_min, L.p.q_max)
            qs, info = ik_dls(L, p, q0)
            if info["convergio"]:
                ok += 1; its.append(info["iter"])
                assert min(np.linalg.norm(wrap(qs - s)) for s in L.ik(p)) < 1e-6
        out[f"dls_{lbl}_ok"] = ok / N; out[f"dls_{lbl}_it"] = float(np.mean(its)); out[f"dls_{lbl}_itmax"] = int(np.max(its))
    p = L.foot(L.random_q(rng))
    t = time.perf_counter(); [L.ik(p) for _ in range(1000)]; ta = (time.perf_counter() - t) / 1000
    t = time.perf_counter(); [ik_dls(L, p, q_ref) for _ in range(300)]; td = (time.perf_counter() - t) / 300
    out.update(t_analitica_us=ta * 1e6, t_dls_us=td * 1e6)
    pu = np.array([L.p.a0 + L.p.L1 + L.p.L2 + 0.2, 0.0, L.p.d1]); q, info = ik_dls(L, pu, q_ref, max_iter=400)
    out.update(dls_inalc_err=info["error"], dls_inalc_it=info["iter"], analitica_inalc=len(L.ik(pu)))
    # cerca de la singularidad de rodilla: objetivo con q3 = 2 grados
    qs_ = np.deg2rad([10, 20, 2.0]); ps = L.foot(qs_); q, info = ik_dls(L, ps, np.deg2rad([0, 5, -100]))
    out.update(dls_sing_it=info["iter"], dls_sing_err=info["error"], dls_sing_w=L.manipulability(qs_))
    return out


def _dinamica(R, T0, A0, q0):
    out = {}
    L = R.legs[0]; ne = LegNE(L); D = AnchoredDynamics(R); z = np.zeros((3, 3))
    qA = R.q_nom[0]; Am = np.array([0.3, 0.4, 0.5]); Om = np.array([1.1, 0.8, 1.7]); t = 0.7
    qf = lambda t: qA + Am * np.sin(Om * t); qdf = lambda t: Am * Om * np.cos(Om * t); qddf = lambda t: -Am * Om ** 2 * np.sin(Om * t)
    tau = ne.inverse(L.frames(qf(t)), qdf(t), qddf(t))["tau"]; h = 1e-6
    dT = (ne.kinetic_energy(qf(t + h), qdf(t + h)) - ne.kinetic_energy(qf(t - h), qdf(t - h))) / (2 * h)
    out["ne_potencia_err"] = abs(tau @ qdf(t) - dT) / abs(dT)
    Mq = ne.mass_matrix(L.frames, qf(t)); out["ne_masa_asim"] = float(np.abs(Mq - Mq.T).max()); out["ne_masa_min_eig"] = float(np.linalg.eigvalsh(Mq).min())
    out["ne_masa_diag"] = np.diag(Mq)
    ff = FreeFloating(R); a, b = A0[1].p, A0[2].p; e = (b - a) / np.linalg.norm(b - a)
    qdd = np.zeros((3, 3)); qdd[0] = [0.3, -0.2, 0.25]
    o = D.leg_inverse(T0, 0, q0[0], np.zeros(3), qdd[0]); Ma = o["n_body"] + np.cross(o["origin"] - a, o["f_body"])
    out["alfa_ne"] = float(e @ Ma) / ff.axis_inertia(T0, q0, a, b); out["alfa_mom"] = ff.swing_axis_rate(T0, q0, qdd.reshape(9), a, b)
    tool = R.tool_point_world(T0)
    casos = []
    for F in ([0, 0, 120.0], [40, 0, 120.0], [40, 30, 120.0], [80, 60, 120.0]):
        F = np.array(F); wext = (F, np.cross(tool - T0[:3, 3], F) + [0, 0, 15.0])
        G, rhs = D.balance(T0, q0, z, z, [0, 1, 2], w_ext=wext)
        f, s, info = optimize_grip(G, rhs, A0)
        mn = [cone_margin(fi, A0[i].n, 0.6, 200.0) for i, fi in enumerate(info["f_min_norma"].reshape(3, 3))]
        op = [cone_margin(fi, A0[i].n, 0.6, 200.0) for i, fi in enumerate(f.reshape(3, 3))]
        casos.append(dict(F=F, m_min=min(mn), m_opt=min(op), s_opt=s, s_min=pyramid_margin(info["f_min_norma"], A0), f_min=info["f_min_norma"].reshape(3, 3), f_opt=f.reshape(3, 3), tau=D.joint_torques(T0, q0, z, z, [0, 1, 2], f)))
    out["agarre"] = casos
    out["tau_perf"] = float(np.abs(casos[0]["tau"]).max())
    # inercial: avance del cuerpo (0,30 m en 6 s) y vuelo de la pata 1 (0,30 m en 3 s)
    Tadv, n = 6.0, 301; ts = np.linspace(0, Tadv, n); tau_ = ts / Tadv; sm = 3 * tau_ ** 2 - 2 * tau_ ** 3
    xs = 0.30 * sm; qs = []; q_prev = q0
    for x in xs:
        Tb = T0.copy(); Tb[0, 3] += x; qq, _ = R.stance_ik(Tb, A0, q_ref=q_prev); qs.append(qq); q_prev = qq
    qs = np.array(qs); dt = ts[1] - ts[0]
    qd = np.gradient(qs, dt, axis=0); qdd = np.gradient(qd, dt, axis=0); ax_ = np.gradient(np.gradient(xs, dt), dt)
    peak = 0.0
    for k in range(n):
        body = dict(a=np.array([ax_[k], 0, 0])); Tb = T0.copy(); Tb[0, 3] += xs[k]
        G, rhs = D.balance(Tb, qs[k], qd[k], qdd[k], [0, 1, 2], body=body)
        f = np.linalg.pinv(G) @ rhs
        peak = max(peak, float(np.abs(D.joint_torques(Tb, qs[k], qd[k], qdd[k], [0, 1, 2], f, body=body)).max()))
    out["tau_avance"] = peak; out["a_avance"] = float(np.abs(ax_).max())
    Tsw, ns = 3.0, 301; ts = np.linspace(0, Tsw, ns); u = ts / Tsw; smv = 3 * u ** 2 - 2 * u ** 3
    p0 = A0[0].p; p1 = p0 + np.array([0.30, 0, 0])
    qv = np.array([min(R.leg_ik_world(T0, 0, p0 + (p1 - p0) * v + 0.12 * np.sin(np.pi * uu) * np.array([0, 0, 1])), key=lambda x: np.linalg.norm(x - q0[0])) for v, uu in zip(smv, u)])
    dt = ts[1] - ts[0]; qdv = np.gradient(qv, dt, axis=0); qddv = np.gradient(qdv, dt, axis=0)
    out["tau_vuelo"] = float(max(np.abs(ne.inverse(L.frames(qv[k]), qdv[k], qddv[k])["tau"]).max() for k in range(ns)))
    out["g_aster"] = 1e-4
    return out


def calcular():
    M = {}
    R = RobotRT3(); L = R.legs[0]; T0 = R.nominal_body_pose(); A0 = R.nominal_anchors()
    q0, _ = R.stance_ik(T0, A0)
    rng = np.random.default_rng(2)
    err, rec, nsol = 0.0, 0, []
    for _ in range(2000):
        q = L.random_q(rng); p = L.foot(q); sols = L.ik(p)
        err = max(err, max(np.linalg.norm(L.foot(s) - p) for s in sols))
        rec += min(np.linalg.norm(wrap(s - q)) for s in sols) < 1e-6
        nsol.append(len(sols))
    M.update(ik_err=err, ik_rec=rec, ik_nmax=max(nsol), ik_nmed=float(np.mean(nsol)))
    rng = np.random.default_rng(4); e = 1e-6; ej = 0.0; ed = 0.0
    for _ in range(200):
        q = L.random_q(rng); J = L.jacobian(q); Jn = np.zeros((3, 3))
        for i in range(3):
            d = np.zeros(3); d[i] = e; Jn[:, i] = (L.foot(q + d) - L.foot(q - d)) / (2 * e)
        ej = max(ej, np.abs(J - Jn).max()); ed = max(ed, abs(np.linalg.det(J) - L.det_jacobian(q)))
    M.update(jac_err=ej, det_err=ed, w_nom=L.manipulability(q0[0]), q_nom=np.rad2deg(R.q_nom[0]))
    M["cierre"] = R.closed_chain_residual(T0, q0, A0)
    Tp = hom(exp_so3([0.05, -0.04, 0.1]), [0.12, -0.07, 0.5]); q2, _ = R.stance_ik(Tp, A0)
    Tb, info = R.body_pose_from_anchors(q2, A0); M["kabsch"] = float(np.abs(Tb - Tp).max())
    M["area_apoyo"] = R.support_polygon_area(A0)
    mob = {}
    for modo in ("S", "lock"):
        for k in (1, 2, 3):
            mob[(modo, k)] = numeric_mobility(R, T0, q0, A0, range(k), modo)
    M["mov"] = mob
    fr = crawl_cycle(R, T0, A0, (0.30, 0, 0)); M["n_cuadros"] = len(fr); M["marcha_ok"] = sum(f["ok"] for f in fr)
    M["w_min_ciclo"] = min(min(R.legs[i].manipulability(f["q"][i]) for i in range(3)) for f in fr)
    M["paso_max"] = {k: max_step(R, T0, A0, d) for k, d in (("+x", (1, 0, 0)), ("-x", (-1, 0, 0)), ("+y", (0, 1, 0)))}
    fr6 = crawl_cycle(R, T0, A0, (0.60, 0, 0)); M["marcha_ok_060"] = sum(f["ok"] for f in fr6); M["n_cuadros_060"] = len(fr6)
    xs = np.linspace(-0.7, 0.7, 141)
    cnt = sum(R.stance_ik(R.body_pose_for_tool([x, y, 0.0]), A0)[1] for x in xs for y in xs)
    M["area_zona"] = cnt * (xs[1] - xs[0]) ** 2
    ff = FreeFloating(R); Nn, dt = 1000, 0.01; t = np.arange(Nn) * dt
    qt = np.repeat(q0[None], Nn, axis=0)
    qt[:, 0, 0] += 0.5 * np.sin(2 * np.pi * t / 5); qt[:, 0, 1] += 0.4 * np.sin(2 * np.pi * t / 5); qt[:, 0, 2] += 0.35 * np.sin(2 * np.pi * t / 2.5)
    poses, coms = ff.simulate(hom(None, [0, 0, 0.55]), qt, dt)
    pb = np.array([p[:3, 3] for p in poses]) - [0, 0, 0.55]; rv = np.array([log_so3(p[:3, :3]) for p in poses])
    M.update(fb_disp=1000 * np.linalg.norm(pb, axis=1).max(), fb_rot=np.rad2deg(np.linalg.norm(rv, axis=1).max()),
             fb_drift=1000 * np.abs(coms - coms[0]).max(), masa=ff.total_mass())
    a, b = A0[1].p, A0[2].p
    for Tt in (3.0, 6.0):
        Ns = int(Tt / 0.02); s = np.linspace(0, 1, Ns); sm = 3 * s ** 2 - 2 * s ** 3
        p0 = A0[0].p; p1 = p0 + np.array([0.30, 0, 0])
        path = np.array([p0 + (p1 - p0) * v + 0.12 * np.sin(np.pi * u) * np.array([0, 0, 1]) for v, u in zip(sm, s)])
        qs = np.repeat(q0[None], Ns, axis=0)
        for k, p in enumerate(path):
            sol = R.leg_ik_world(T0, 0, p); qs[k, 0] = min(sol, key=lambda x: np.linalg.norm(x - q0[0]))
        th = ff.swing_axis_response(T0, qs, Tt / (Ns - 1), a, b)
        M[f"axis_{int(Tt)}"] = (np.rad2deg(np.abs(th).max()), np.rad2deg(th[-1]))
    M["I_axis"] = ff.axis_inertia(T0, q0, a, b)
    T = R.body_pose_for_tool([0.10, 0.05, 0.0]); G = grasp_matrix(T[:3, 3], A0)
    tool = R.tool_point_world(T); F = np.array([0, 0, 120.0])
    w = np.concatenate([F, np.cross(tool - T[:3, 3], F) + [0, 0, 15.0]])
    f = distribute_forces(G, w).reshape(3, 3)
    M["f_anc"] = f; M["marg"] = [cone_margin(fi, A0[i].n, 0.6, 200.0) for i, fi in enumerate(f)]
    M["rank3"] = wrench_rank(G); M["rank2"] = wrench_rank(grasp_matrix(T[:3, 3], A0[:2]))
    M.update(_dls(R, L)); M.update(_dinamica(R, T0, A0, q0))
    return M


if __name__ == "__main__":
    for k, v in calcular().items():
        if k == "agarre":
            for c in v: print("  caso", c["F"], round(c["m_min"], 1), round(c["m_opt"], 1), round(c["s_min"], 1), round(c["s_opt"], 1))
            continue
        print(k, v)
