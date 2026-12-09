"""Experimentos Monte Carlo E1–E5 del capítulo 7. Uso:  python scripts/montecarlo.py [semillas] [E1,E2,...]

Escribe figuras/resultados_mc.json (se reescribe tras cada experimento). Usa 2 procesos."""
import sys, os, json, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vo.sim import SimCfg, run
from vo.posegraph import solve_policy, ate, POLICIES

OUT = os.path.join(os.path.dirname(__file__), "..", "figuras", "resultados_mc.json")
TERR = ["rocoso", "dunas", "regolito", "mixto"]


def _metrics(cfg):
    r = run(cfg)
    m = r["metrics"]
    m["_cfg"] = dict(terrain=cfg.terrain, mode=cfg.mode, seed=cfg.seed)
    return m


def _loops(cfg_policies):
    cfg, pols = cfg_policies
    r = run(cfg)
    out = dict(seed=cfg.seed, n_cand=len(r["loops"]), n_true=int(sum(l["true"] for l in r["loops"])), pols={})
    for p in pols:
        s = solve_policy(r, p)
        out["pols"][p] = dict(ate=ate(s["poses"], r["kf_truth"]), tp=s["tp"], fp=s["fp"])
    return out


def agg(rows, keys=("ate", "final", "drift_pct", "rpe", "nees", "vo_fail", "prec", "n_inl", "t_ms")):
    out = {}
    for k in keys:
        v = np.array([r.get(k, np.nan) for r in rows], float)
        v = v[np.isfinite(v)]
        out[k] = dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0, n=int(len(v))) if len(v) else None
    out["n"] = len(rows)
    return out


def save(res):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)


def main():
    ns = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    which = sys.argv[2].split(",") if len(sys.argv) > 2 else ["E1", "E2", "E3", "E4", "E5"]
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res["n_seeds"] = ns
    seeds = list(range(ns))
    pool = Pool(2)
    t0 = time.time()

    if "E1" in which:                                  # terreno × estimador
        cfgs, keys = [], []
        for ter in TERR:
            for mode in ("odom", "vo", "icp", "fusion"):
                for s in seeds:
                    cfgs.append(SimCfg(terrain=ter, mode=mode, seed=s)); keys.append((ter, mode))
        rows = pool.map(_metrics, cfgs, chunksize=1)
        res["E1"] = {}
        for ter in TERR:
            res["E1"][ter] = {m: agg([r for r, k in zip(rows, keys) if k == (ter, m)]) for m in ("odom", "vo", "icp", "fusion")}
        save(res); print("E1", round(time.time() - t0), "s", flush=True)

    if "E2" in which:                                  # aliasing: guiado vs no guiado según rep
        reps = [0.0, 0.3, 0.6, 0.9, 1.0]
        cfgs, keys = [], []
        for rp in reps:
            for g in (True, False):
                for s in seeds:
                    cfgs.append(SimCfg(terrain="dunas", mode="vo", guided=g, seed=s, laps=0.8, overrides=dict(rep=rp))); keys.append((rp, g))
        rows = pool.map(_metrics, cfgs, chunksize=1)
        res["E2"] = {"reps": reps, "guiado": {}, "no_guiado": {}}
        for rp in reps:
            for g, name in ((True, "guiado"), (False, "no_guiado")):
                res["E2"][name][str(rp)] = agg([r for r, k in zip(rows, keys) if k == (rp, g)])
        save(res); print("E2", round(time.time() - t0), "s", flush=True)

    if "E3" in which:                                  # poca textura (VO) y poco relieve (ICP)
        dens = [0.1, 0.2, 0.4, 0.8, 1.6, 3.2]
        amps = [0, 20, 60, 150, 400]            # número de rocas (relieve de escala métrica) sobre regolito liso
        cfgs, keys = [], []
        for d in dens:
            for mode in ("vo", "fusion"):
                for s in seeds:
                    cfgs.append(SimCfg(terrain="regolito", mode=mode, seed=s, laps=0.8, overrides=dict(density=d, sal_mean=0.5))); keys.append(("dens", d, mode))
        for a in amps:
            for mode in ("icp", "fusion"):
                for s in seeds:
                    cfgs.append(SimCfg(terrain="regolito", mode=mode, seed=s, laps=0.8, overrides=dict(undul_amp=0.0, ripple_amp=0.0, n_rocks=a))); keys.append(("amp", a, mode))
        rows = pool.map(_metrics, cfgs, chunksize=1)
        res["E3"] = {"dens": dens, "amps": amps, "vs_dens": {}, "vs_amp": {}}
        for d in dens:
            for mode in ("vo", "fusion"):
                res["E3"]["vs_dens"][f"{d}|{mode}"] = agg([r for r, k in zip(rows, keys) if k == ("dens", d, mode)])
        for a in amps:
            for mode in ("icp", "fusion"):
                res["E3"]["vs_amp"][f"{a}|{mode}"] = agg([r for r, k in zip(rows, keys) if k == ("amp", a, mode)])
        save(res); print("E3", round(time.time() - t0), "s", flush=True)

    if "E4" in which:                                  # cierres de lazo en terreno repetitivo
        res["E4"] = {}
        for path in ("lazo", "carriles"):
            for mi in (6, 12):
                jobs = [(SimCfg(terrain="dunas", mode="odom", guided=False, loops=True, path=path, seed=s, loop_min_inl=mi,
                                overrides=dict(rep=1.0)), POLICIES) for s in seeds]
                rows = pool.map(_loops, jobs, chunksize=1)
                ent = dict(n_cand=float(np.mean([r["n_cand"] for r in rows])), n_true=float(np.mean([r["n_true"] for r in rows])), pols={})
                for p in POLICIES:
                    a = np.array([r["pols"][p]["ate"] for r in rows])
                    tp = np.array([r["pols"][p]["tp"] for r in rows]); fp = np.array([r["pols"][p]["fp"] for r in rows])
                    ent["pols"][p] = dict(ate_mean=float(a.mean()), ate_std=float(a.std(ddof=1)), ate_median=float(np.median(a)), tp=float(tp.mean()), fp=float(fp.mean()),
                                          ate_all=[float(x) for x in a])
                res["E4"][f"{path}|{mi}"] = ent
                save(res); print("E4", path, mi, round(time.time() - t0), "s", flush=True)

    if "E5" in which:                                  # consistencia: covarianza consciente de la geometría vs. isótropa
        cfgs, keys = [], []
        for ter in TERR:
            for da in (True, False):
                for s in seeds:
                    cfgs.append(SimCfg(terrain=ter, mode="fusion", degen_aware=da, gate=True, seed=s)); keys.append((ter, da))
        rows = pool.map(_metrics, cfgs, chunksize=1)
        res["E5"] = {}
        for ter in TERR:
            res["E5"][ter] = {("consciente" if da else "isotropa"): agg([r for r, k in zip(rows, keys) if k == (ter, da)]) for da in (True, False)}
        save(res); print("E5", round(time.time() - t0), "s", flush=True)
    print("fin", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
