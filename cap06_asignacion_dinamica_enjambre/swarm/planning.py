"""Evaluación de rutas con energía e inserción de recargas; inserción óptima de una tarea en una ruta.

Una *ruta* es la lista ordenada de ids de tarea de un robot. `eval_route` la recorre con el modelo de
energía y devuelve su utilidad, insertando automáticamente visitas al cargador cuando la batería no
alcanza para la tarea siguiente más el regreso a un cargador (reserva). Es la función de la que beben
todos los algoritmos de asignación (subasta, CBBA, búsqueda local central).
"""
from __future__ import annotations
import math
from dataclasses import dataclass

INF = float("inf")


@dataclass
class Ctx:
    world: object
    p: object                 # Params
    chargers: list
    tasks: dict               # id -> Task
    t_plan: float = 0.0       # instante de la planificación (origen del horizonte de relevos)

    def nearest_charger(self, pos):
        best, bd = None, INF
        for k, c in enumerate(self.chargers):
            d = self.world.dist(pos, c.pos)
            if d < bd:
                best, bd = k, d
        return best, bd


def _ok(util=-INF):
    return dict(ok=False, util=util)


def eval_route(ctx: Ctx, s: dict, route, t0: float = 0.0, detail: bool = False):
    """Recorre `route` desde el estado s (x, y, E, E_max, caps, leak) en el instante t0.

    Devuelve dict(ok, util, t_end, E_end, pos_end, charges, steps). Si alguna tarea es imposible
    (capacidad ausente o energía insuficiente incluso tras recargar), ok = False.
    """
    P, w = ctx.p, ctx.world
    pos = (s["x"], s["y"])
    E, t, Emax = s["E"], t0, s["E_max"]
    p_idle = P.p_base + s.get("leak", 0.0)
    kmove = (P.p_move + p_idle) / P.v / 3600.0            # Wh por metro efectivo
    util, charges, steps = 0.0, 0, []
    res_E = P.reserve * Emax
    for tid in route:
        T = ctx.tasks[tid]
        if not T.caps <= s["caps"]:
            return _ok()
        for attempt in (0, 1):
            d = w.dist(pos, T.pos)
            if d == INF:
                return _ok()
            e_leg = kmove * d
            if T.kind == "relay":
                e_work, dur = 0.0, 0.0
            else:
                dur = T.dur
                e_work = (T.power + p_idle) * dur / 3600.0
                if T.kind == "rescue":
                    e_work += T.amount / P.eta_transfer
            _, dch = ctx.nearest_charger(T.pos)
            e_back = kmove * dch
            E_after = E - e_leg - e_work
            if E_after - e_back >= res_E:
                break
            if attempt == 1:
                return _ok()
            # insertar recarga antes de esta tarea
            k, dc = ctx.nearest_charger(pos)
            if k is None or dc == INF:
                return _ok()
            e_to = kmove * dc
            if E - e_to < 0.02 * Emax:
                return _ok()
            ch = ctx.chargers[k]
            t += dc / P.v
            tgt = P.charge_target * Emax
            t += max(0.0, tgt - (E - e_to)) / ch.power * 3600.0
            E, pos = tgt, ch.pos
            charges += 1
            if detail:
                steps.append(("charge", k, t))
        t += d / P.v
        E -= e_leg
        pos = T.pos
        if T.kind == "relay":
            hold = (E - e_back - res_E) / (p_idle + P.p_relay) * 3600.0
            if hold <= 0:
                return _ok()
            hold = min(hold, P.relay_horizon)
            # solo cuenta el servicio dentro del horizonte móvil [t_plan, t_plan + H]: un relevo tardío no vale nada
            served = max(0.0, min(t + hold, ctx.t_plan + P.relay_horizon) - t)
            util += T.value * served - P.lam_E * e_leg
            if detail:
                steps.append(("relay", tid, t))
            t += hold
            E -= (p_idle + P.p_relay) * hold / 3600.0
            continue
        t += dur
        E -= e_work
        util += (T.value * math.exp(-t / P.tau) if t <= T.t_close else 0.0) - P.lam_E * (e_leg + e_work)
        if detail:
            steps.append(("task", tid, t))
    return dict(ok=True, util=util, t_end=t, E_end=E, pos_end=pos, charges=charges, steps=steps)


def route_utility(ctx, s, route, t0=0.0) -> float:
    r = eval_route(ctx, s, route, t0)
    return r["util"] if r["ok"] else -INF


def best_insertion(ctx: Ctx, s: dict, route: list, task, t0: float = 0.0, base: float | None = None):
    """Mejor posición de inserción de `task` en `route`: (ganancia marginal, posición). (-inf, -1) si no cabe."""
    if base is None:
        base = route_utility(ctx, s, route, t0)
        if base == -INF:
            base = 0.0
    n = len(route)
    has_relay = n > 0 and ctx.tasks[route[-1]].kind == "relay"
    if task.kind == "relay":
        if has_relay:
            return -INF, -1
        slots = [n]
    elif has_relay:
        slots = range(0, n)              # antes del relevo terminal
    else:
        slots = range(0, n + 1)
    best, bk = -INF, -1
    for k in slots:
        r = route[:k] + [task.id] + route[k:]
        u = route_utility(ctx, s, r, t0)
        if u > -INF and u - base > best:
            best, bk = u - base, k
    return best, bk


def prune_route(ctx, s, route, t0=0.0):
    """Quita de la ruta las tareas que el robot ya no puede hacer (capacidad perdida o energía)."""
    out = []
    for tid in route:
        cand = out + [tid]
        if ctx.tasks[tid].done:
            continue
        if route_utility(ctx, s, cand, t0) > -INF:
            out = cand
    return out
