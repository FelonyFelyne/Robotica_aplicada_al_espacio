"""Experimentos Monte Carlo del capítulo. Uso: python scripts/montecarlo.py [seeds]  -> figuras/mc.json"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from multiprocessing import Pool
from swarm import make_scenario, random_faults, Sim, make_policy, Params

POL = ["static", "greedy", "cbba", "central"]
KS = [0, 2, 4, 6]
OUT = os.path.join(os.path.dirname(__file__), "..", "figuras", "mc.json")


def run_one(args):
    seed, k, pol, kw = args
    sc = make_scenario(seed, **kw.get("scen", {})) if "params" not in kw else make_scenario(seed, params=Params(**kw["params"]))
    F = random_faults(np.random.default_rng(1000 + seed), k, sc["T"], len(sc["robots"]))
    s = Sim(sc, make_policy(pol), F, detect_scale=kw.get("detect_scale", 1.0))
    r = s.run()
    aff = [x for x in r.recovery if x[2] > 0]              # solo fallos que dejaron tareas huérfanas
    unrec = sum(1 for x in aff if x[3] is None)
    rec = [x[3] for x in aff if x[3] is not None]
    return dict(seed=seed, k=k, pol=pol, value=r.value, done=r.done["sample"], uptime=float(np.mean(r.relay_uptime)),
                link_late=r.link_late, deaths=r.deaths, stranded=r.stranded, rescued=r.rescued, msgs=r.msgs, churn=r.churn,
                unrec=unrec, nfault=len(aff), nfault_all=len(r.recovery), rec=rec, kinds=[x[1] for x in aff],
                recs=[(x[1], x[3], x[2]) for x in r.recovery], wasted=r.wasted, energy=r.energy_used)


def main(S=20):
    t0 = time.time()
    jobs = [(s, k, p, {}) for s in range(S) for k in KS for p in POL]
    with Pool(2) as pool:
        main_res = pool.map(run_one, jobs, chunksize=4)
    print("MC principal", round(time.time() - t0), "s", flush=True)
    sens = []
    jobs = [(s, 4, "cbba", dict(detect_scale=d)) for s in range(10) for d in (0.0, 1.0, 4.0, 10.0, 20.0)]
    jobs += [(s, 4, p, dict(detect_scale=d)) for s in range(10) for d in (0.0, 1.0, 4.0, 10.0, 20.0) for p in ("static", "central")]
    with Pool(2) as pool:
        sens = pool.map(run_one, [(a, b, c, dict(d)) for a, b, c, d in jobs], chunksize=4)
    for r, j in zip(sens, jobs):
        r["detect_scale"] = j[3]["detect_scale"]
    print("sens detección", round(time.time() - t0), "s", flush=True)
    comm = []
    jobs = [(s, 4, p, dict(params=dict(comm_range=R))) for s in range(10) for R in (90.0, 120.0, 140.0, 200.0) for p in ("greedy", "cbba", "central")]
    with Pool(2) as pool:
        comm = pool.map(run_one, jobs, chunksize=4)
    for r, j in zip(comm, jobs):
        r["comm_range"] = j[3]["params"]["comm_range"]
    print("sens alcance", round(time.time() - t0), "s", flush=True)
    json.dump(dict(main=main_res, detect=sens, comm=comm, S=S), open(OUT, "w"))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
