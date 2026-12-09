"""Generación de escenarios (terreno, robots, tareas, cargadores) y de fallos aleatorios."""
from __future__ import annotations
import numpy as np
from .models import Params, Task, Charger, Fault, CAPS
from .world import World

BASE = (50.0, 200.0)


def make_scenario(seed: int = 0, n_robots: int = 8, n_sample: int = 36, T: float = 4 * 3600.0, params: Params | None = None,
                  relay_rate: float = 0.02, n_posts: int = 3, soft: int = 6, rocks: int = 12):
    """Misión de 4 h: base con cargador en el borde oeste, tres puestos de relevo hacia un grupo de muestras lejano."""
    rng = np.random.default_rng(seed)
    P = params or Params()
    far_c = np.array([470.0, 220.0])
    base = np.array(BASE)
    posts = [tuple(base + (far_c - base) * (k + 1) / (n_posts + 1.0)) for k in range(n_posts)]
    world = World.random(rng, n_rocks=rocks, n_soft=soft, keep=[BASE] + posts)
    posts = [world.free_cell_near(p) for p in posts]
    chargers = [Charger(world.free_cell_near(BASE), slots=3, power=250.0)]

    tasks = []
    nk = n_sample // 3
    kinds = ([("core", frozenset(("mobility", "drill", "spectro")), 1800.0, 45.0, 30.0)] * nk +
             [("spec", frozenset(("mobility", "spectro")), 900.0, 15.0, 15.0)] * nk +
             [("img", frozenset(("mobility", "camera")), 450.0, 10.0, 8.0)] * (n_sample - 2 * nk))
    # reparto geográfico: 30 % cerca de la base, 30 % zona media, 40 % grupo lejano
    zones = rng.permutation(np.array([0] * int(0.3 * n_sample) + [1] * int(0.3 * n_sample) + [2] * (n_sample - 2 * int(0.3 * n_sample))))
    for k, (kind, caps, dur, pw, val) in enumerate(kinds):
        z = zones[k]
        if z == 0:
            p = (rng.uniform(100, 230), rng.uniform(60, 340))
        elif z == 1:
            p = (rng.uniform(250, 380), rng.uniform(60, 340))
        else:
            p = (rng.uniform(420, 560), rng.uniform(150, 290))
        p = world.free_cell_near(p)
        far = np.hypot(p[0] - BASE[0], p[1] - BASE[1]) > P.comm_range
        tc = float("inf")        # sin plazos duros en este capítulo (la utilidad ya descuenta el retraso)
        tasks.append(Task(f"{kind}{k}", "sample", p, caps, dur, pw, val * (1.3 if z == 2 else 1.0), t_close=tc, link_required=bool(far)))
    for k, p in enumerate(posts):
        tasks.append(Task(f"relay{k}", "relay", p, frozenset(("mobility", "radio")), 0.0, 0.0, relay_rate, post=k))

    # reparto de sensores: todos tienen movilidad y radio; cada sensor lo llevan >= 3 robots
    perm = rng.permutation(n_robots)
    combos = [{"camera", "spectro", "drill"}, {"spectro", "drill"}, {"camera", "spectro"}, {"camera"}]
    robots = []
    for i in range(n_robots):
        caps = {"mobility", "radio"} | combos[int(np.where(perm == i)[0][0]) % 4]
        a = 2 * np.pi * i / n_robots
        p = world.free_cell_near((BASE[0] + 25 * np.cos(a), BASE[1] + 25 * np.sin(a)))
        robots.append(dict(id=i, x=p[0], y=p[1], caps=caps))
    return dict(world=world, params=P, chargers=chargers, robots=robots, tasks=tasks, T=T, base=BASE, posts=posts, seed=seed)


FAULT_KINDS = [("drill", 0.12), ("spectro", 0.12), ("camera", 0.12), ("radio", 0.14), ("fade", 0.25), ("leak", 0.25)]


def random_faults(rng: np.random.Generator, k: int, T: float, n_robots: int, t_lo=0.10, t_hi=0.60):
    """k fallos en robots distintos, instantes uniformes en [t_lo, t_hi]·T."""
    if k == 0:
        return []
    names = [n for n, _ in FAULT_KINDS]
    p = np.array([w for _, w in FAULT_KINDS]); p = p / p.sum()
    who = rng.choice(n_robots, size=min(k, n_robots), replace=False)
    out = []
    for r in who:
        kind = str(rng.choice(names, p=p))
        prm = rng.uniform(0.2, 0.4) if kind == "fade" else (rng.uniform(15, 30) if kind == "leak" else 0.0)
        out.append(Fault(float(rng.uniform(t_lo, t_hi) * T), int(r), kind, float(prm)))
    return sorted(out, key=lambda f: f.t)


def targeted_faults(T: float, kind_relay: str = "leak", t_relay: float = 0.30, t_sensor: float = 0.40):
    """Peor caso razonable: pierde la batería el robot que sostiene un relevo y, más tarde, un sensor el robot que más trabaja."""
    return [Fault(t_relay * T, -1, kind_relay, 35.0 if kind_relay == "leak" else 0.25),
            Fault(t_sensor * T, -2, "drill")]
