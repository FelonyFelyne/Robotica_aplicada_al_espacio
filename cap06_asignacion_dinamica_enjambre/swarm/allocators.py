"""Algoritmos de asignación sobre rutas: subasta secuencial, búsqueda local central y CBBA.

Todos reciben `agents` (instantáneas de estado: id, x, y, E, E_max, caps, leak, t0), las tareas abiertas y
devuelven `routes` {id_robot: [ids de tarea]} más el número de mensajes que habría costado.
Cada algoritmo usa la misma función de utilidad (`planning.eval_route`).
"""
from __future__ import annotations
from .planning import best_insertion, route_utility, INF


def _bonus(ctx, prior, tid, aid, gain):
    return gain * (1.0 + ctx.p.incumbency) if prior.get(tid) == aid else gain


# ---------------------------------------------------------------------------------------------
def greedy_auction(ctx, agents, tasks, keep=None, prior=None):
    """Subasta secuencial de un ítem (SSI): cada tarea libre, por valor decreciente, va a la mejor oferta.

    `keep`: rutas que se conservan sin tocar (los demás robots solo reciben tareas nuevas).
    Mensajes: 1 convocatoria + n ofertas + 1 adjudicación por tarea.
    """
    prior = prior or {}
    A = {a["id"]: a for a in agents}
    routes = {i: list((keep or {}).get(i, [])) for i in A}
    assigned = {t for r in routes.values() for t in r}
    prio = {"relay": 0, "rescue": 1, "sample": 2}   # infraestructura y rescate se subastan antes que las muestras
    free = sorted((t for t in tasks if t.id not in assigned and not t.done), key=lambda t: (prio[t.kind], -t.value))
    msgs = 0
    for T in free:
        msgs += 2 + len(A)
        best, bi, bk = 0.0, None, -1
        for i, a in A.items():
            g, k = best_insertion(ctx, a, routes[i], T, a.get("t0", 0.0))
            if k < 0:
                continue
            g = _bonus(ctx, prior, T.id, i, g)
            if g > best:
                best, bi, bk = g, i, k
        if bi is not None:
            routes[bi].insert(bk, T.id)
    return routes, msgs


def central_ls(ctx, agents, tasks, prior=None, passes=2):
    """Planificador central con información completa: inserción global voraz + búsqueda local (reubicar)."""
    prior = prior or {}
    A = {a["id"]: a for a in agents}
    routes = {i: [] for i in A}
    pend = [t for t in tasks if not t.done]
    msgs = 2 * len(A)
    # fase 1: par (tarea, robot) de mayor ganancia marginal, repetidamente
    while pend:
        best, bt, bi, bk = 0.0, None, None, -1
        for T in pend:
            for i, a in A.items():
                g, k = best_insertion(ctx, a, routes[i], T, a.get("t0", 0.0))
                if k < 0:
                    continue
                g = _bonus(ctx, prior, T.id, i, g)
                if g > best:
                    best, bt, bi, bk = g, T, i, k
        if bt is None:
            break
        routes[bi].insert(bk, bt.id)
        pend.remove(bt)
    # fase 2: reubicar tareas si mejora la utilidad total
    tasks_by_id = {t.id: t for t in tasks}
    for _ in range(passes):
        improved = False
        for i in list(routes):
            for tid in list(routes[i]):
                a_i = A[i]
                r_wo = [x for x in routes[i] if x != tid]
                u_i_old = route_utility(ctx, a_i, routes[i], a_i.get("t0", 0.0))
                u_i_new = route_utility(ctx, a_i, r_wo, a_i.get("t0", 0.0)) if r_wo else 0.0
                loss = u_i_old - (u_i_new if u_i_new > -INF else 0.0)
                bj, bk, bg = None, -1, loss * (1 + 1e-6) + 1e-9
                for j, a_j in A.items():
                    if j == i:
                        continue
                    g, k = best_insertion(ctx, a_j, routes[j], tasks_by_id[tid], a_j.get("t0", 0.0))
                    if k >= 0:
                        g = _bonus(ctx, prior, tid, j, g)
                        if g > bg:
                            bj, bk, bg = j, k, g
                if bj is not None:
                    routes[i] = r_wo
                    routes[bj].insert(bk, tid)
                    improved = True
        if not improved:
            break
    return routes, msgs


# ---------------------------------------------------------------------------------------------
def cbba(ctx, agents, tasks, adj, prior=None, max_rounds=80, bundle_max=8, eps=0.0, info=None):
    """Consensus-Based Bundle Algorithm (Choi, Brunet y How, 2009), versión síncrona.

    Fase 1: cada agente construye su paquete añadiendo la tarea de mayor ganancia marginal que supere la oferta
    ganadora conocida. Fase 2: intercambia (y, z, s) con sus vecinos de `adj` y aplica la tabla de reglas de
    consenso; si pierde una tarea, libera esa y las posteriores de su paquete. Devuelve (rutas, mensajes, rondas).
    """
    prior = prior or {}
    open_t = [t for t in tasks if not t.done]
    tids = [t.id for t in open_t]
    T_by = {t.id: t for t in open_t}
    ids = [a["id"] for a in agents]
    A = {a["id"]: a for a in agents}
    y = {i: {j: 0.0 for j in tids} for i in ids}
    z = {i: {j: None for j in tids} for i in ids}
    s = {i: {k: 0 for k in ids} for i in ids}
    bundle = {i: [] for i in ids}
    path = {i: [] for i in ids}
    msgs = 0
    better = lambda b1, i1, b2, i2: (b1 > b2) or (b1 == b2 and i1 < i2)   # desempate por id menor

    def build(i):
        a = A[i]
        while len(bundle[i]) < bundle_max:
            bj, bc, bk = None, 0.0, -1
            for j in tids:
                if j in bundle[i]:
                    continue
                g, k = best_insertion(ctx, a, path[i], T_by[j], a.get("t0", 0.0))
                if k < 0:
                    continue
                c = _bonus(ctx, prior, j, i, g)
                if c > 1e-12 and better(c, i, y[i][j] + (eps if z[i][j] not in (None, i) else 0.0), z[i][j] if z[i][j] is not None else 10 ** 9) and c > bc:
                    bj, bc, bk = j, c, k
            if bj is None:
                break
            bundle[i].append(bj)
            path[i].insert(bk, bj)
            y[i][bj], z[i][bj] = bc, i

    def release_from(i, j):
        n = bundle[i].index(j)
        for jj in bundle[i][n:]:
            if z[i][jj] == i:
                z[i][jj], y[i][jj] = None, 0.0
            path[i].remove(jj)
        del bundle[i][n:]

    def receive(i, k, rnd, snap_y, snap_z, snap_s):
        """Reglas de consenso del agente i al recibir los datos del vecino k. Devuelve True si algo cambió."""
        changed = False
        for j in tids:
            zk, zi = snap_z[j], z[i][j]
            yk, yi = snap_y[j], y[i][j]
            act = None                                   # 'update' | 'reset' | None
            sk = lambda m: snap_s.get(m, 0)
            if zk == k:
                if zi == i:
                    if better(yk, k, yi, i):
                        act = "update"
                elif zi == k:
                    act = "update"
                elif zi is not None:
                    if sk(zi) > s[i][zi] or better(yk, k, yi, zi):
                        act = "update"
                else:
                    act = "update"
            elif zk == i:
                if zi == k:
                    act = "reset"
                elif zi is not None and zi != i:
                    if sk(zi) > s[i][zi]:
                        act = "reset"
            elif zk is not None:                        # zk = m distinto de i y k
                m = zk
                if zi == i:
                    if sk(m) > s[i][m] and better(yk, m, yi, i):
                        act = "update"
                elif zi == k:
                    act = "update" if sk(m) > s[i][m] else "reset"
                elif zi == m:
                    if sk(m) > s[i][m]:
                        act = "update"
                elif zi is not None:                    # zi = n distinto de i, k, m
                    n = zi
                    if sk(m) > s[i][m] and sk(n) > s[i][n]:
                        act = "update"
                    elif sk(m) > s[i][m] and better(yk, m, yi, n):
                        act = "update"
                    elif sk(n) > s[i][n] and s[i][m] > sk(m):
                        act = "reset"
                else:
                    if sk(m) > s[i][m]:
                        act = "update"
            else:                                       # zk = None
                if zi == k:
                    act = "update"
                elif zi is not None and zi != i:
                    if sk(zi) > s[i][zi]:
                        act = "update"
            if act == "update" and (zi != zk or yi != yk):
                z[i][j], y[i][j] = zk, yk
                changed = True
            elif act == "reset" and zi is not None:
                z[i][j], y[i][j] = None, 0.0
                changed = True
        # marcas de tiempo
        s[i][k] = rnd
        for m in ids:
            if m != i and m != k:
                s[i][m] = max(s[i][m], snap_s.get(m, 0))
        return changed

    rounds = 0
    seen = {}
    cbba.info = dict(cycled=False, converged=False)
    for rnd in range(1, max_rounds + 1):
        rounds = rnd
        for i in ids:
            build(i)
        snaps = {i: (dict(y[i]), dict(z[i]), dict(s[i])) for i in ids}
        changed = False
        for i in ids:
            for k in adj.get(i, ()):
                msgs += 1
                if receive(i, k, rnd, *snaps[k]):
                    changed = True
            for j in list(bundle[i]):
                if j in bundle[i] and z[i][j] != i:
                    release_from(i, j)
                    changed = True
        if not changed and all(len(bundle[i]) == len(path[i]) for i in ids):
            # una ronda más sin cambios en la fase de construcción también cuenta
            built = False
            for i in ids:
                n0 = len(bundle[i])
                build(i)
                built |= len(bundle[i]) != n0
            if not built:
                cbba.info["converged"] = True
                break
        # con utilidades que no cumplen rendimientos decrecientes puede aparecer un ciclo (p. ej. dos robots que se
        # intercambian una tarea en cada ronda): se detecta al repetirse un estado y se detiene con la asignación actual
        state = (tuple(tuple(path[i]) for i in ids), tuple(tuple(z[i][j] for j in tids) for i in ids))
        seen[state] = seen.get(state, 0) + 1
        if seen[state] >= 3:                    # el mismo estado tres veces: ciclo
            cbba.info["cycled"] = True
            break
    return {i: list(path[i]) for i in ids}, msgs, rounds
