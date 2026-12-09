"""Políticas de (re)asignación que usa el simulador: static, greedy (subasta), cbba y central."""
from __future__ import annotations
from .allocators import greedy_auction, central_ls, cbba
from .planning import prune_route


def _prior(sim):
    return sim.owners()


def _agents(sim, t, parts):
    sim.ctx.t_plan = t
    return [sim.snapshot(r, t) for r in parts]


def _prune_keep(sim, parts, t):
    keep = {}
    for r in parts:
        s = sim.snapshot(r, t)
        keep[r.id] = prune_route(sim.ctx, s, [x for x in r.route if not sim.tasks[x].done], s["t0"])
    return keep


class Static:
    """Plan central inicial y nada más: los fallos no provocan reasignación."""
    name = "static"

    def replan(self, sim, t, why):
        parts = sim.participants()
        routes, m = central_ls(sim.ctx, _agents(sim, t, parts), sim.open_tasks())
        sim.res.msgs += m
        sim.apply_routes(routes, parts)


class Greedy:
    """La base subasta cada tarea libre (SSI); las rutas vivas no se tocan. Solo participan robots con enlace a la base."""
    name = "greedy"

    def replan(self, sim, t, why):
        parts = [r for r in sim.participants() if r.id in sim.conn]
        keep = _prune_keep(sim, parts, t)
        routes, m = greedy_auction(sim.ctx, _agents(sim, t, parts), sim.open_tasks(), keep=keep, prior=_prior(sim))
        sim.res.msgs += m
        sim.apply_routes(routes, parts)


class Central:
    """Referencia: optimización central completa con información perfecta e instantánea (ignora el alcance de radio)."""
    name = "central"

    def replan(self, sim, t, why):
        parts = sim.participants()
        routes, m = central_ls(sim.ctx, _agents(sim, t, parts), sim.open_tasks(), prior=_prior(sim))
        sim.res.msgs += m
        sim.apply_routes(routes, parts)


class CBBA:
    """CBBA descentralizado: cada componente conexa del grafo de radio resuelve su propio consenso."""
    name = "cbba"

    def __init__(self, bundle_max=8):
        self.bundle_max = bundle_max
        self.last_rounds = 0

    def components(self, sim, parts):
        ids = {r.id for r in parts}
        seen, comps = set(), []
        # la componente de la base primero
        order = sorted(ids, key=lambda i: (i not in sim.conn, i))
        for i in order:
            if i in seen:
                continue
            comp, st = set(), [i]
            while st:
                u = st.pop()
                if u in comp:
                    continue
                comp.add(u)
                st.extend(v for v in sim.adj.get(u, ()) if v in ids and v not in comp)
            seen |= comp
            comps.append(comp)
        return comps

    def replan(self, sim, t, why):
        parts = sim.participants()
        prior = _prior(sim)
        pool = {x.id: x for x in sim.open_tasks()}
        owner = sim.owners()
        rounds = 0
        for comp in self.components(sim, parts):
            members = [r for r in parts if r.id in comp]
            # tareas que sigue conociendo la componente: libres + las de sus miembros
            outside = {tid for tid, o in owner.items() if o not in comp and sim.robots[o].alive and "radio" in sim.robots[o].known
                       and o not in {r.id for r in parts}}
            tasks = [T for T in pool.values() if T.id not in outside]
            adj = {i: {j for j in sim.adj.get(i, ()) if j in comp} for i in comp}
            routes, m, rd = cbba(sim.ctx, _agents(sim, t, members), tasks, adj, prior=prior, bundle_max=self.bundle_max)
            rounds = max(rounds, rd)
            sim.res.msgs += m
            sim.apply_routes(routes, members)
            for tid in [x for r in routes.values() for x in r]:
                pool.pop(tid, None)          # lo adjudicado a esta componente ya no está disponible para otras
        self.last_rounds = rounds


def make_policy(name: str):
    return dict(static=Static, greedy=Greedy, central=Central, cbba=CBBA)[name]()
