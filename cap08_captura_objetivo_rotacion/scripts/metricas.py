"""Cifras que se citan en el capítulo. Uso: python scripts/metricas.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from capture.orbit import *
from capture.rotation import exp_so3
from capture.target import Target, propagate_attitude, invariants, handle_state_inertial, to_lvlh, axisymmetric_omega
from capture.chaser import ChaserParams, Timeline, simulate_final_approach, capture_metrics
from capture.rendezvous import hop_plan, hop_nonlinear_miss, dv_vs_time
from capture.contact import contact_impulse, required_thrust, max_tumble_rate, effective_mass

A_ORB = RE + 400e3
N_ORB = mean_motion(A_ORB)
T_ORB = 2 * np.pi / N_ORB
W_BASE = np.array([0.02, 0.03, 0.045])
W_MOD = float(np.linalg.norm(W_BASE))


def validar_cw():
    rt, vt = circular_state(A_ORB); out = {}
    for off in (100.0, 1000.0, 10000.0):
        for k in (1, 5):
            p0 = np.array([0, -off, 0.0]); v0 = np.array([0.0, 0.0, 0.0])
            pc, _ = cw_propagate(p0, v0, N_ORB, k * T_ORB)
            rc0, vc0 = lvlh_to_inertial(rt, vt, p0, v0)
            rt1, vt1 = kepler_rk4(rt, vt, k * T_ORB, 5.0); rc1, vc1 = kepler_rk4(rc0, vc0, k * T_ORB, 5.0)
            pn, _ = inertial_to_lvlh(rt1, vt1, rc1, vc1)
            out[(off, k)] = (float(np.linalg.norm(pc - pn)), float(np.linalg.norm(pc - pn) / off))
    # órbita relativa libre con deriva nula (condición de Hill): elipse 2:1
    p0 = np.array([100.0, 0, 0]); v0 = np.array([0, -2 * N_ORB * 100.0, 0]); ts = np.linspace(0, T_ORB, 200)
    tray = np.array([cw_propagate(p0, v0, N_ORB, t)[0] for t in ts])
    return dict(tabla=out, elipse=tray, deriva=float(tray[-1, 1] - tray[0, 1]))


def largo_alcance():
    pl = hop_plan([-1000.0, -100.0, -15.0], [T_ORB / 2, T_ORB / 4], N_ORB)
    miss = [hop_nonlinear_miss(-1000.0, -100.0, T_ORB / 2), hop_nonlinear_miss(-100.0, -15.0, T_ORB / 4)]
    Ts = np.linspace(0.15 * T_ORB, 1.85 * T_ORB, 120)
    return dict(plan=pl, miss=miss, Ts=Ts, dvT=dv_vs_time(-1000.0, -100.0, N_ORB, Ts),
                dv_total=sum(h["dv"] for h in pl), t_total=sum(h["T"] for h in pl))


def giros(target=None):
    target = target or Target(); I = target.I; res = {}
    cases = {"eje de mayor inercia (y)": np.array([0.002, W_MOD, 0.002]), "eje intermedio (x)": np.array([W_MOD, 0.003, 0.002]),
             "eje de menor inercia (z)": np.array([0.002, 0.002, W_MOD]), "general": W_BASE}
    for k, w0 in cases.items():
        h = propagate_attitude(I, np.eye(3), w0, 0.25, 6000)    # 1500 s
        T0, H0 = invariants(I, w0)
        dT = max(abs(invariants(I, w)[0] / T0 - 1) for w in h.w); dH = max(abs(invariants(I, w)[1] / H0 - 1) for w in h.w)
        v = np.array([np.linalg.norm(handle_state_inertial(R, w, wd, target.r_h)[1]) for R, w, wd in zip(h.R, h.w, h.wd)])
        res[k] = dict(h=h, w0=w0, dT=dT, dH=dH, vmax=float(v.max()), vrms=float(np.sqrt(np.mean(v ** 2))),
                      flips=int(np.sum(np.diff(np.sign(h.w[:, 0])) != 0)) if "intermedio" in k else 0, v=v)
    return res


def puntos_agarre(target=None, dur=1500.0):
    target = target or Target(); h = propagate_attitude(target.I, np.eye(3), W_BASE, 0.25, int(dur / 0.25)); res = {}
    H_I = np.array([R @ (target.I @ w) for R, w in zip(h.R, h.w)])
    for nm, rho in target.box_points().items():
        vs, as_ = [], []
        for R, w, wd in zip(h.R, h.w, h.wd):
            _, v, a = handle_state_inertial(R, w, wd, rho); vs.append(np.linalg.norm(v)); as_.append(np.linalg.norm(a))
        # ángulo medio entre el eje de la cara y la dirección del momento angular (inercial, constante)
        ang = np.mean([np.degrees(np.arccos(abs(np.dot(R @ (rho / np.linalg.norm(rho)), H_I[0] / np.linalg.norm(H_I[0]))))) for R in h.R])
        res[nm] = dict(vrms=float(np.sqrt(np.mean(np.square(vs)))), vmax=float(np.max(vs)), arms=float(np.sqrt(np.mean(np.square(as_)))), ang=float(ang))
    return res


def aproximacion_final():
    T = Target(); s = simulate_final_approach(T, W_BASE); m = capture_metrics(s)
    return dict(sim=s, met=m, dv=s["dv"], sat=s["sat_frac"], umax=float(np.linalg.norm(s["u"], axis=1).max()), taumax=float(np.linalg.norm(s["tau"], axis=1).max()),
                dist_min=float(s["dist_cm"].min()), t_total=s["tl"].total)


def casos_de_giro():
    T = Target(); out = {}
    for k, w0 in {"eje de mayor inercia (y)": np.array([0.002, W_MOD, 0.002]), "eje intermedio (x)": np.array([W_MOD, 0.003, 0.002]),
                  "eje de menor inercia (z)": np.array([0.002, 0.002, W_MOD]), "general": W_BASE}.items():
        s = simulate_final_approach(T, w0); m = capture_metrics(s)
        out[k] = dict(met=m, dv=s["dv"], umax=float(np.linalg.norm(s["u"], axis=1).max()), sat=s["sat_frac"])
    return out


def barrido(ks=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0), Fs=(20.0, 40.0, 80.0)):
    T = Target(); res = {}
    for F in Fs:
        for k in ks:
            s = simulate_final_approach(T, W_BASE * k, cp=ChaserParams(F_max=F)); m = capture_metrics(s)
            res[(F, k)] = dict(ok=m["ok"], pos=m["pos"], sat=s["sat_frac"], dv=s["dv"], w_deg=float(np.degrees(W_MOD * k)))
    return dict(res=res, ks=ks, Fs=Fs, rho=float(np.linalg.norm(T.r_h + (ChaserParams().L_g + Timeline().s0) * T.a_h)))


def sesgo_actitud(biases=(0.0, 1.0, 2.0, 3.0, 5.0)):
    T = Target(); out = {}
    for b in biases:
        s = simulate_final_approach(T, W_BASE, R_bias=exp_so3(np.deg2rad(b) * np.array([0, 0, 1.0]))); out[b] = capture_metrics(s)
    return out


def contacto():
    cp = ChaserParams(); T = Target(); h = propagate_attitude(T.I, np.eye(3), W_BASE, 0.25, int(570 / 0.25))
    vs = [np.linalg.norm(handle_state_inertial(R, w, wd, T.r_h)[1]) for R, w, wd in zip(h.R, h.w, h.wd)]
    v_sin = float(np.max(vs)); sim = aproximacion_final()
    v_con = float(sim["sim"]["tip_vrel"][-1])
    return dict(mu=effective_mass(cp.mass, T.mass), v_sin=v_sin, I_sin=contact_impulse(cp.mass, T.mass, v_sin), v_con=v_con, I_con=contact_impulse(cp.mass, T.mass, v_con),
                v_mean=float(np.mean(vs)))


def calcular():
    M = dict(cw=validar_cw(), lejos=largo_alcance(), giros=giros(), pts=puntos_agarre(), fin=aproximacion_final(), casos=casos_de_giro(),
             barr=barrido(), sesgo=sesgo_actitud())
    M["contacto"] = contacto(); M["n"] = N_ORB; M["T"] = T_ORB
    return M


if __name__ == "__main__":
    M = calcular()
    print("n", M["n"], "T[min]", M["T"] / 60)
    for k, v in M["cw"]["tabla"].items(): print("CW vs no lineal", k, round(v[0], 2), "m", f"{100 * v[1]:.3f} %")
    print("deriva Hill", M["cw"]["deriva"])
    print("largo alcance", [(round(h["dv"], 3), round(h["T"] / 60, 1)) for h in M["lejos"]["plan"]], "miss", M["lejos"]["miss"], "dv", M["lejos"]["dv_total"], "t", M["lejos"]["t_total"] / 60)
    for k, v in M["giros"].items(): print("giro", k, f"dT {v['dT']:.1e} dH {v['dH']:.1e} vmax {v['vmax']:.3f} vrms {v['vrms']:.3f} flips {v['flips']}")
    for k, v in M["pts"].items(): print("agarre", k, {a: round(b, 3) for a, b in v.items()})
    f = M["fin"]; print("final", f["met"], "dv", f["dv"], "sat", f["sat"], "umax", f["umax"], "tau", f["taumax"], "dmin", f["dist_min"])
    for k, v in M["casos"].items(): print("caso", k, v["met"]["ok"], round(v["dv"], 2), round(v["umax"], 1), round(v["sat"], 3))
    for (F, k), v in M["barr"]["res"].items(): print("barrido", F, k, round(v["w_deg"], 1), v["ok"], round(v["pos"], 3), round(v["sat"], 2))
    for b, m in M["sesgo"].items(): print("sesgo", b, {a: (round(c, 3) if not isinstance(c, bool) else c) for a, c in m.items()})
    print("contacto", M["contacto"])
