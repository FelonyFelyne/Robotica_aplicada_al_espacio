"""Terreno en rejilla y distancias efectivas (Dijkstra con 8 vecinos).

El mapa es una rejilla de celdas de `cs` metros. Cada celda tiene un factor de coste de terreno
(1 = firme, >1 = suelo blando o rocoso, inf = obstáculo). La "distancia efectiva" de una ruta es la
longitud geométrica multiplicada por el factor medio de las celdas atravesadas: sirve igual para el
tiempo y para la energía de desplazamiento, que son proporcionales a ella.
"""
from __future__ import annotations
import heapq
import numpy as np

_NB = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
       (-1, -1, 2 ** 0.5), (-1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5), (1, 1, 2 ** 0.5)]


class World:
    def __init__(self, nx=60, ny=40, cs=10.0, factor=None):
        self.nx, self.ny, self.cs = nx, ny, cs
        self.factor = np.ones((nx, ny)) if factor is None else np.asarray(factor, float)
        self._fields: dict[tuple, tuple] = {}
        self._flat = self.factor.ravel().tolist()

    # --- construcción -----------------------------------------------------------------------
    @classmethod
    def random(cls, rng: np.random.Generator, nx=60, ny=40, cs=10.0, n_rocks=14, n_soft=6, keep=()):
        """Terreno con rocas/cráteres (obstáculos) y manchas de suelo blando. `keep` = puntos (m) que se dejan libres."""
        f = np.ones((nx, ny))
        xx, yy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        for _ in range(n_soft):
            cx, cy, r = rng.uniform(0, nx), rng.uniform(0, ny), rng.uniform(3, 7)
            f[(xx - cx) ** 2 + (yy - cy) ** 2 < r * r] = 1.6
        for _ in range(n_rocks):
            cx, cy, r = rng.uniform(0, nx), rng.uniform(0, ny), rng.uniform(1.5, 4.0)
            f[(xx - cx) ** 2 + (yy - cy) ** 2 < r * r] = np.inf
        w = cls(nx, ny, cs, f)
        for p in keep:                       # despeja un círculo de 3 celdas alrededor de cada punto de interés
            cx, cy = w.cell(p)
            m = (xx - cx) ** 2 + (yy - cy) ** 2 <= 9
            w.factor[m] = np.where(np.isinf(w.factor[m]), 1.0, w.factor[m])
        w._flat = w.factor.ravel().tolist()
        return w

    @property
    def size(self):
        return self.nx * self.cs, self.ny * self.cs

    def cell(self, p):
        i = int(p[0] // self.cs); j = int(p[1] // self.cs)
        return (0 if i < 0 else self.nx - 1 if i >= self.nx else i, 0 if j < 0 else self.ny - 1 if j >= self.ny else j)

    def center(self, c):
        return ((c[0] + 0.5) * self.cs, (c[1] + 0.5) * self.cs)

    # --- Dijkstra desde una celda (listas planas: ~15 ms por campo) ------------------------------
    def field(self, c):
        """(dist, parent) desde la celda c, con índice plano i*ny+j. parent[k] = siguiente celda hacia c."""
        if c in self._fields:
            return self._fields[c]
        nx, ny, cs = self.nx, self.ny, self.cs
        f = self._flat
        INF = float("inf")
        dist = [INF] * (nx * ny)
        par = [-1] * (nx * ny)
        k0 = c[0] * ny + c[1]
        dist[k0] = 0.0
        h = [(0.0, k0)]
        while h:
            d, u = heapq.heappop(h)
            if d > dist[u]:
                continue
            ui, uj = divmod(u, ny)
            fu = f[u]
            for dx, dy, l in _NB:
                vi, vj = ui + dx, uj + dy
                if vi < 0 or vj < 0 or vi >= nx or vj >= ny:
                    continue
                v = vi * ny + vj
                fv = f[v]
                if fv == INF:
                    continue
                if dx and dy and (f[(ui + dx) * ny + uj] == INF or f[ui * ny + vj] == INF):
                    continue                       # no cortar esquinas de obstáculos
                nd = d + l * cs * 0.5 * (fu + fv)
                if nd < dist[v]:
                    dist[v] = nd
                    par[v] = u
                    heapq.heappush(h, (nd, v))
        self._fields[c] = (dist, par)
        return self._fields[c]

    def dist(self, a, b) -> float:
        """Distancia efectiva (m) entre dos puntos (xy en metros). Usa el campo que ya esté calculado."""
        ca, cb = self.cell(a), self.cell(b)
        if ca == cb:
            return float(np.hypot(a[0] - b[0], a[1] - b[1]))
        if cb in self._fields or ca not in self._fields:
            return self.field(cb)[0][ca[0] * self.ny + ca[1]]
        return self._fields[ca][0][cb[0] * self.ny + cb[1]]

    def path(self, a, b):
        """Lista de puntos (m) de a a b siguiendo el camino mínimo."""
        ca, cb = self.cell(a), self.cell(b)
        pts = [tuple(a)]
        k = ca[0] * self.ny + ca[1]
        kb = cb[0] * self.ny + cb[1]
        par = self.field(cb)[1]
        while k != kb:
            k = par[k]
            pts.append(self.center(divmod(k, self.ny)))
        pts.append(tuple(b))
        return pts

    def free_cell_near(self, p):
        """Celda libre más cercana a p (para colocar puntos de interés)."""
        c = self.cell(p)
        if np.isfinite(self.factor[c]):
            return p
        for r in range(1, 12):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    v = (c[0] + dx, c[1] + dy)
                    if 0 <= v[0] < self.nx and 0 <= v[1] < self.ny and np.isfinite(self.factor[v]):
                        return self.center(v)
        return p
