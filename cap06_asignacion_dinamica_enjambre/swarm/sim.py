"""Simulador de la misión: dinámica de robots, energía, comunicaciones, fallos y replanificación."""
from __future__ import annotations
import copy
import math
from dataclasses import dataclass, field
import numpy as np
from .models import Robot, Task, Fault, CAPS
from .planning import Ctx, eval_route, prune_route

STATE_CODE = {"idle": 0, "move": 1, "work": 2, "queue": 3, "charge": 4, "hold": 5, "stranded": 6, "dead": 7}
P_HIB = 4.0       # consumo en modo supervivencia de un robot varado [W]


@dataclass
class Result:
    value: float = 0.0
    value_kind: dict = field(default_factory=lambda: dict(sample=0.0, relay=0.0, rescue=0.0))
    done: dict = field(default_factory=lambda: dict(sample=0, relay=0, rescue=0))
    n_tasks: int = 0
    n_sample_tasks: int = 0
    link_late: int = 0              # muestras terminadas sin enlace (valor reducido)
    relay_uptime: list = field(default_factory=list)
    deaths: int = 0
    stranded: int = 0
    rescued: int = 0
    msgs: int = 0
    replans: int = 0
    churn: int = 0                  # tareas que cambian de robot en una replanificación
    wasted: int = 0                 # viajes a una tarea ya hecha por otro
    recovery: list = field(default_factory=list)   # (t_fallo, tipo, nº de tareas afectadas, tiempo de recuperación | None)
    energy_used: float = 0.0
    hist: dict | None = None


class Sim:
    def __init__(self, scen, policy, faults=(), record=False, detect_scale: float = 1.0):
        self.w, self.P, self.chargers = scen["world"], scen["params"], scen["chargers"]
        self.base, self.T = scen["base"], scen["T"]
        self.posts = scen["posts"]
        self.robots = [Robot(r["id"], r["x"], r["y"], self.P.E_max, self.P.E_max, set(r["caps"]), set(r["caps"]), self.P.E_max)
                       for r in scen["robots"]]
        self.tasks = {t.id: copy.copy(t) for t in scen["tasks"]}
        self.ctx = Ctx(self.w, self.P, self.chargers, self.tasks)
        self.policy = policy
        self.faults = sorted(faults, key=lambda f: f.t)
        self.detect_scale = detect_scale
        self.pending_detect = []        # (t_detect, robot_id, kind)
        self.slots = [[] for _ in self.chargers]
        self.queue = [[] for _ in self.chargers]
        self.res = Result(n_tasks=len(self.tasks), n_sample_tasks=sum(t.kind == "sample" for t in self.tasks.values()))
        self.res.relay_uptime = [0.0] * len(self.posts)
        self.t = 0.0
        self.conn: set = set()
        self.need_replan = True
        self.last_plan = -1e9
        self.records = [] if record else None
        self.watch = []                 # seguimiento de recuperación: dict(t, kind, tasks, t_rec)
        self.fault_log = []
        self._rescue_n = 0
        self.plan_log = []              # (t, {robot: ruta}) tras cada replanificación

    # ------------------------------------------------------------------------------------------
    def R(self, i):
        return self.robots[i]

    def kmove(self, r):
        P = self.P
        return (P.p_move + P.p_base + r.leak) / P.v / 3600.0

    # --- comunicaciones -------------------------------------------------------------------------
    def comm(self):
        """Grafo de comunicaciones real: robots vivos con radio sana + base. Devuelve (conectados a la base, adyacencia)."""
        R_c = self.P.comm_range
        nodes = [r for r in self.robots if r.alive and "radio" in r.caps]
        adj = {r.id: set() for r in nodes}
        near_base = {r.id for r in nodes if math.hypot(r.x - self.base[0], r.y - self.base[1]) <= R_c}
        for a in nodes:
            for b in nodes:
                if a.id < b.id and math.hypot(a.x - b.x, a.y - b.y) <= R_c:
                    adj[a.id].add(b.id); adj[b.id].add(a.id)
        for a in near_base:                   # la base reenvía: los robots a su alcance se ven entre sí
            for b in near_base:
                if a != b:
                    adj[a].add(b)
        seen, st = set(near_base), list(near_base)
        while st:
            u = st.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v); st.append(v)
        return seen, adj

    # --- instantáneas y rutas -------------------------------------------------------------------
    def snapshot(self, r, t):
        P = self.P
        s = dict(id=r.id, x=r.x, y=r.y, E=r.E, E_max=r.known_E_max or r.E_max, caps=set(r.known), leak=r.leak, t0=t)
        if r.state == "work":
            T = self.tasks[r.cur]
            rem = r.work_left
            s.update(x=T.pos[0], y=T.pos[1], t0=t + rem,
                     E=r.E - (T.power + P.p_base + r.leak) * rem / 3600.0 - (T.amount / P.eta_transfer if T.kind == "rescue" else 0.0))
        return s

    def participants(self):
        return [r for r in self.robots if r.alive and "radio" in r.known and r.state not in ("stranded", "dead") and "radio" in r.caps]

    def owners(self):
        o = {}
        for r in self.robots:
            if not r.alive:
                continue
            for tid in r.route:
                o.setdefault(tid, r.id)
            if isinstance(r.cur, str) and r.state in ("hold", "work"):
                o[r.cur] = r.id
        return o

    def open_tasks(self):
        locked = {r.cur for r in self.robots if r.state == "work" and isinstance(r.cur, str)}
        return [t for t in self.tasks.values() if not t.done and t.id not in locked]

    def apply_routes(self, routes, parts):
        owners_before = self.owners()
        for r in parts:
            if r.id not in routes:
                continue
            new = [x for x in routes[r.id] if not self.tasks[x].done]
            if r.state == "hold" and isinstance(r.cur, str):
                if r.cur in new:
                    new.remove(r.cur)
                    r.release_pending = False
                else:
                    r.release_pending = True
            r.route = new
            if r.state == "move" and (not new or r.leg_target != new[0]):
                r.state, r.leg, r.cur = "idle", [], None
        owners_after = self.owners()
        for tid, o in owners_after.items():
            if tid in owners_before and owners_before[tid] != o:
                self.res.churn += 1
        self.res.replans += 1
        self.last_plan = self.t
        self.plan_log.append((self.t, {r.id: list(r.route) + ([r.cur] if isinstance(r.cur, str) and r.state in ('work', 'hold') else []) for r in self.robots}))

    # --- fallos ---------------------------------------------------------------------------------
    def apply_fault(self, f: Fault):
        if f.robot < 0:                       # fallo dirigido: -1 = el robot que sostiene un relevo, -2 = el que más trabaja
            if f.robot == -1:
                cand = [x for x in self.robots if x.alive and x.state == "hold"]
            else:
                cand = [x for x in self.robots if x.alive and x.state in ("work", "move") and {"drill", "spectro"} <= x.caps]
            if not cand:
                cand = [x for x in self.robots if x.alive and x.state not in ("charge", "queue")] or [x for x in self.robots if x.alive]
            f = Fault(f.t, cand[0].id, f.kind, f.param)
        r = self.robots[f.robot]
        if not r.alive:
            return
        P = self.P
        affected = list(r.route) + ([r.cur] if isinstance(r.cur, str) and r.state in ("work", "hold", "move") else [])
        if f.kind in CAPS:
            r.caps.discard(f.kind)
            if f.kind != "radio":
                affected = [x for x in affected if f.kind in self.tasks[x].caps]
                if isinstance(r.cur, str) and r.state == "work" and f.kind in self.tasks[r.cur].caps:
                    r.state, r.cur, r.work_left = "idle", None, 0.0
                r.route = [x for x in r.route if f.kind not in self.tasks[x].caps]
            else:
                r.route = []
                if r.state in ("move", "work", "hold", "queue"):
                    if r.state in ("queue",):
                        for q in self.queue:
                            if r.id in q:
                                q.remove(r.id)
                    r.state, r.cur, r.leg = "idle", None, []
            delay = P.detect_radio if f.kind == "radio" else P.detect_sensor
        elif f.kind == "fade":
            r.E_max *= f.param
            r.E = min(r.E, r.E_max)
            delay = P.detect_sensor
            affected = list(r.route)
        elif f.kind == "leak":
            r.leak += f.param
            delay = P.detect_sensor
            affected = list(r.route)
        else:
            raise ValueError(f.kind)
        self.pending_detect.append((self.t + delay * self.detect_scale, r.id, f.kind))
        self.fault_log.append((self.t, r.id, f.kind))
        self.watch.append(dict(t=self.t, kind=f.kind, robot=r.id, tasks=[x for x in affected if not self.tasks[x].done], t_rec=None))

    def process_detections(self):
        keep = []
        for (td, i, kind) in self.pending_detect:
            if td > self.t:
                keep.append((td, i, kind))
                continue
            r = self.robots[i]
            if kind in CAPS:
                r.known.discard(kind)
            else:
                r.known_E_max = r.E_max
            self.need_replan = True
        self.pending_detect = keep

    # --- recuperación ----------------------------------------------------------------------------
    def update_watch(self):
        own = self.owners()
        for w in self.watch:
            if w["t_rec"] is not None:
                continue
            ok = True
            for tid in w["tasks"]:
                if self.tasks[tid].done:
                    continue
                o = own.get(tid)
                if o is None or o == w["robot"] or not self.robots[o].alive:
                    ok = False
                    break
            if ok:
                w["t_rec"] = self.t

    # --- movimiento -----------------------------------------------------------------------------
    def start_leg(self, r, dest, target):
        r.leg = self.w.path((r.x, r.y), dest)
        r.leg_i = 1
        geom = sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(r.leg[:-1], r.leg[1:])) or 1e-9
        eff = max(self.w.dist((r.x, r.y), dest), geom)
        r.leg_scale = eff / geom
        r.leg_target = target
        r.state = "move"

    def advance(self, r):
        adv = self.P.v * self.P.dt / r.leg_scale
        while adv > 1e-9 and r.leg_i < len(r.leg):
            nx_, ny_ = r.leg[r.leg_i]
            d = math.hypot(nx_ - r.x, ny_ - r.y)
            if d <= adv:
                r.x, r.y, adv = nx_, ny_, adv - d
                r.leg_i += 1
            else:
                r.x += (nx_ - r.x) * adv / d
                r.y += (ny_ - r.y) * adv / d
                adv = 0
        return r.leg_i >= len(r.leg)

    # --- decisión local de cada robot ------------------------------------------------------------------
    def decide(self, r):
        P, ctx = self.P, self.ctx
        k, dch = ctx.nearest_charger((r.x, r.y))
        at_ch = dch < 12.0
        e_home = self.kmove(r) * dch
        if not at_ch and r.E < e_home * 1.02 + 0.5:
            r.state, r.cur, r.route_hold = "stranded", None, True
            self.res.stranded += 1
            self.make_rescue(r)
            return
        if not at_ch and r.E - e_home < 0.04 * r.E_max:
            return self.go_charge(r)
        while r.route and (self.tasks[r.route[0]].done):
            r.route.pop(0)
        while r.route:
            tid = r.route[0]
            T = self.tasks[tid]
            snap = dict(id=r.id, x=r.x, y=r.y, E=r.E, E_max=r.E_max, caps=set(r.caps), leak=r.leak)
            ev = eval_route(ctx, snap, [tid], self.t, detail=True)
            if not ev["ok"]:
                r.route.pop(0)
                self.need_replan = True
                continue
            if ev["charges"] > 0:
                return self.go_charge(r)
            r.cur = tid
            self.start_leg(r, T.pos, tid)
            return
        r.cur = None
        if not at_ch and r.E < 0.55 * r.E_max:
            return self.go_charge(r)
        r.state = "idle"

    def go_charge(self, r):
        best, bk = 1e18, 0
        for k, c in enumerate(self.chargers):
            d = self.w.dist((r.x, r.y), c.pos) + 150.0 * (len(self.queue[k]) + len(self.slots[k]) >= c.slots) * len(self.queue[k])
            if d < best:
                best, bk = d, k
        r.cur = ("charge", bk)
        self.start_leg(r, self.chargers[bk].pos, ("charge", bk))

    def make_rescue(self, r):
        P = self.P
        self._rescue_n += 1
        T = Task(f"rescue{r.id}_{self._rescue_n}", "rescue", (r.x, r.y), frozenset(("mobility", "radio")), 600.0, 0.0, 60.0,
                 target=r.id, amount=0.12 * P.E_max)
        self.tasks[T.id] = T
        self.res.n_tasks += 1
        self.need_replan = True

    def arrive(self, r):
        """El robot llegó al final de su tramo."""
        P = self.P
        tgt = r.leg_target
        r.leg = []
        if isinstance(tgt, tuple) and tgt[0] == "charge":
            k = tgt[1]
            if len(self.slots[k]) < self.chargers[k].slots:
                self.slots[k].append(r.id); r.state = "charge"
            else:
                self.queue[k].append(r.id); r.state = "queue"
            return
        T = self.tasks[tgt]
        if r.route and r.route[0] == tgt:
            r.route.pop(0)
        if T.done:
            self.res.wasted += 1
            r.state, r.cur = "idle", None
            return
        if T.kind == "relay":
            r.state, r.cur = "hold", tgt
            r.release_pending = False
        else:
            r.state, r.cur, r.work_left = "work", tgt, T.dur

    # --- un paso -----------------------------------------------------------------------------------
    def step(self):
        P, dt, t = self.P, self.P.dt, self.t
        while self.faults and self.faults[0].t <= t:
            self.apply_fault(self.faults.pop(0))
        self.process_detections()
        conn, adj = self.comm()
        self.conn, self.adj = conn, adj
        # replanificación
        if self.policy.name != "static":
            if self.need_replan or t - self.last_plan >= P.replan_period:
                self.policy.replan(self, t, "evento" if self.need_replan else "periodica")
                self.need_replan = False
        elif t == 0.0:
            self.policy.replan(self, t, "inicial")
            self.need_replan = False
        else:
            self.need_replan = False

        # cargadores: promover de la cola
        for k, c in enumerate(self.chargers):
            while self.queue[k] and len(self.slots[k]) < c.slots:
                i = self.queue[k].pop(0)
                if self.robots[i].alive and self.robots[i].state == "queue":
                    self.slots[k].append(i); self.robots[i].state = "charge"

        # relevos: ocupantes por puesto
        occ = {}
        for r in self.robots:
            if r.alive and r.state == "hold" and isinstance(r.cur, str) and self.tasks[r.cur].kind == "relay":
                occ.setdefault(self.tasks[r.cur].post, []).append(r)

        for r in self.robots:
            if not r.alive:
                continue
            load = P.p_base + r.leak
            st = r.state
            if st == "idle":
                self.decide(r)
                st = r.state
            if st == "move":
                load += P.p_move
                if self.advance(r):
                    self.arrive(r)
            elif st == "work":
                T = self.tasks[r.cur]
                load += T.power
                r.work_left -= dt
                if r.work_left <= 0:
                    self.complete(r, T, r.id in conn)
            elif st == "charge":
                load = 0.0
                k = r.cur[1] if isinstance(r.cur, tuple) else 0
                r.E = min(r.E_max, r.E + self.chargers[k].power * dt / 3600.0)
                if r.E >= P.charge_target * r.E_max - 1e-9:
                    self.slots[k].remove(r.id)
                    r.state, r.cur = "idle", None
            elif st == "hold":
                load += P.p_relay
                T = self.tasks[r.cur]
                # relevo: sale si hay otro ocupante y ya no le toca, o por reserva de energía
                k_, dch = self.ctx.nearest_charger((r.x, r.y))
                low = r.E - self.kmove(r) * dch < 0.04 * r.E_max
                relieved = getattr(r, "release_pending", False) and len(occ.get(T.post, [])) >= 2
                if low or relieved:
                    occ[T.post] = [x for x in occ.get(T.post, []) if x.id != r.id]
                    r.state, r.cur = "idle", None
                    r.release_pending = False
                    self.need_replan = True
                elif r.id in conn:
                    self.res.value_kind["relay"] += T.value * dt      # prioridad de planificación, no puntuación de misión
                    self.res.relay_uptime[T.post] += dt / self.T
                    self.res.done["relay"] = 1
            elif st == "stranded":
                load = P_HIB
            if st != "charge":
                e = load * dt / 3600.0
                r.E -= e
                self.res.energy_used += e
            if r.E <= 0.0:
                r.E, r.alive, r.state = 0.0, False, "dead"
                self.res.deaths += 1
                self.need_replan = True
        # rescates: transferencia al terminar se gestiona en complete(); cancelar si el varado murió
        for T in self.tasks.values():
            if T.kind == "rescue" and not T.done and not self.robots[T.target].alive:
                T.done = True
        self.update_watch()
        if self.records is not None:
            self.records.append((t, [(r.x, r.y, r.E, STATE_CODE[r.state]) for r in self.robots]))
        self.t += dt

    def complete(self, r, T, connected):
        P = self.P
        T.done = True
        r.state, r.cur = "idle", None
        if T.kind == "sample":
            f = 1.0 if (not T.link_required or connected) else P.link_penalty
            if f < 1.0:
                self.res.link_late += 1
            v = T.value * math.exp(-self.t / P.tau) * f if self.t <= T.t_close else 0.0
        elif T.kind == "rescue":
            tgt = self.robots[T.target]
            if tgt.alive and tgt.state == "stranded":
                tgt.E = min(tgt.E_max, tgt.E + T.amount)
                tgt.state, tgt.cur = "idle", None
                r.E -= T.amount / P.eta_transfer
                self.res.rescued += 1
                v = T.value
            else:
                v = 0.0
        else:
            v = 0.0
        self.res.value += v
        self.res.value_kind[T.kind] += v
        self.res.done[T.kind] += 1
        self.need_replan = self.need_replan or False

    def run(self):
        n = int(self.T / self.P.dt)
        for _ in range(n):
            self.step()
        for w in self.watch:
            self.res.recovery.append((w["t"], w["kind"], len(w["tasks"]), None if w["t_rec"] is None else w["t_rec"] - w["t"]))
        if self.records is not None:
            self.res.hist = dict(t=np.array([x[0] for x in self.records]),
                                 rob=np.array([[list(q) for q in x[1]] for x in self.records]), faults=list(self.fault_log))
        return self.res
