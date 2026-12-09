"""Terreno sintético: relieve, textura (puntos de referencia con descriptor) y repetición.

Cuatro clases de terreno que combinan dos dificultades independientes:
  * **repetición**: una fracción `rep` de los puntos de referencia son copias de una plantilla que se repite en una
    retícula de periodos (lam_x, lam_y); copias en celdas distintas son casi indistinguibles (alias perceptual);
  * **poca textura**: pocos puntos con baja saliencia, de modo que pocos se detectan en cada imagen.
El relieve (para el sensor de profundidad) es independiente de la textura: lomas suaves, ondulaciones periódicas y rocas.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from scipy.spatial import cKDTree

DESC_DIM = 16


@dataclass
class TerrainSpec:
    name: str = "rocoso"
    size: float = 90.0            # lado del cuadrado de terreno [m] (centrado en el origen)
    res: float = 0.05             # resolución del mapa de alturas [m]
    undul_amp: float = 0.30       # lomas suaves: amplitud [m] y longitud de onda [m]
    undul_L: float = 14.0
    ripple_amp: float = 0.0       # ondulaciones periódicas (rizaduras de arena): amplitud [m]
    ripple_L: float = 1.6         # y periodo [m]
    ripple_dir: float = 30.0      # dirección del vector de onda [grados]
    n_rocks: int = 1200           # rocas (gaussianas)
    rock_amp: tuple = (0.08, 0.35)
    density: float = 2.5          # puntos de referencia por m2
    sal_mean: float = 0.7         # probabilidad media de detección de un punto
    rep: float = 0.0              # grado de repetición de los descriptores, 0 (únicos) a 1 (idénticos entre periodos)
    lam: tuple = (1.6, 2.4)       # periodos de la retícula de textura [m]
    copy_jitter: float = 0.03     # dispersión de posición de las copias de la plantilla [m]
    copy_uniq: float = 0.25       # parte única (aleatoria) del descriptor de cada copia
    slip_sigma: float = 0.03      # desviación del deslizamiento de ruedas (fracción de la distancia)
    slip_bias: float = 0.0        # deslizamiento medio: la rueda recorre (1+sesgo)·distancia real


CLASSES = {
    "rocoso": TerrainSpec(name="rocoso"),
    "dunas": TerrainSpec(name="dunas", undul_amp=0.25, ripple_amp=0.07, n_rocks=40, density=2.0, sal_mean=0.55,
                         rep=0.9, slip_sigma=0.08, slip_bias=0.06),
    "regolito": TerrainSpec(name="regolito", undul_amp=0.10, undul_L=30.0, n_rocks=0, density=0.60, sal_mean=0.30,
                            rep=0.0, slip_sigma=0.05, slip_bias=0.03),
    "mixto": TerrainSpec(name="mixto", undul_amp=0.10, undul_L=30.0, ripple_amp=0.03, n_rocks=0, density=1.0,
                         sal_mean=0.30, rep=0.9, slip_sigma=0.08, slip_bias=0.06),
}


def make_spec(name: str, **kw) -> TerrainSpec:
    return replace(CLASSES[name], **kw)


class Terrain:
    def __init__(self, spec: TerrainSpec, seed: int = 0):
        self.spec = spec
        rng = np.random.default_rng(seed)
        n = int(spec.size / spec.res)
        self.n, self.half = n, spec.size / 2
        xs = (np.arange(n) + 0.5) * spec.res - self.half
        X, Y = np.meshgrid(xs, xs, indexing="ij")
        H = np.zeros((n, n))
        ph, dr = rng.uniform(0, 6.28, 2), rng.uniform(0, 6.28, 2)
        for k in range(2):
            H += spec.undul_amp / 2 * np.sin(2 * np.pi * (X * np.cos(dr[k]) + Y * np.sin(dr[k])) / (spec.undul_L * (0.7 + 0.6 * k)) + ph[k])
        if spec.ripple_amp > 0:
            d = np.deg2rad(spec.ripple_dir)
            H += spec.ripple_amp * np.sin(2 * np.pi * (X * np.cos(d) + Y * np.sin(d)) / spec.ripple_L)
        for _ in range(spec.n_rocks):
            cx, cy = rng.uniform(-self.half, self.half, 2)
            s, a = rng.uniform(0.25, 0.7), rng.uniform(*spec.rock_amp)
            i0, j0 = int((cx + self.half) / spec.res), int((cy + self.half) / spec.res)
            w = int(4 * s / spec.res)
            sl_i, sl_j = slice(max(0, i0 - w), min(n, i0 + w)), slice(max(0, j0 - w), min(n, j0 + w))
            H[sl_i, sl_j] += a * np.exp(-((X[sl_i, sl_j] - cx) ** 2 + (Y[sl_i, sl_j] - cy) ** 2) / (2 * s * s))
        self.H = H
        # --- puntos de referencia ------------------------------------------------------------------
        # Una fracción `rep` de los puntos son copias de una plantilla que se repite en una retícula de periodos `lam`
        # (con una pequeña dispersión): posición *y* descriptor se repiten, como las crestas de unas dunas. El resto son
        # puntos únicos de posición y descriptor aleatorios.
        lo, hi = -self.half + 5, self.half - 5
        area = (hi - lo) ** 2
        lx, ly = spec.lam
        pos, dsc, rep = [], [], []
        if spec.rep > 0:
            K = max(1, int(round(spec.density * spec.rep * lx * ly)))
            tp = rng.uniform(0, 1, (K, 2)) * [lx, ly]
            td = rng.normal(size=(K, DESC_DIM)); td /= np.linalg.norm(td, axis=1, keepdims=True)
            ii, jj = np.meshgrid(np.arange(int((hi - lo) / lx) + 1), np.arange(int((hi - lo) / ly) + 1), indexing="ij")
            org = np.c_[ii.ravel() * lx + lo, jj.ravel() * ly + lo]                      # (cells, 2)
            P = (org[:, None, :] + tp[None]).reshape(-1, 2) + rng.normal(0, spec.copy_jitter, (len(org) * K, 2))
            D = np.repeat(td[None], len(org), 0).reshape(-1, DESC_DIM)
            D = D + spec.copy_uniq * rng.normal(size=D.shape) / np.sqrt(DESC_DIM)
            ok = (P > lo).all(1) & (P < hi).all(1)
            tsal = rng.beta(*self._ab(spec.sal_mean), K)                                   # la saliencia también se repite
            self._rep_sal = np.repeat(tsal[None], len(org), 0).reshape(-1)[ok]
            pos.append(P[ok]); dsc.append(D[ok]); rep.append(np.ones(ok.sum(), bool))
        mu_n = int(spec.density * (1 - spec.rep) * area)
        pos.append(rng.uniform(lo, hi, (mu_n, 2)))
        dsc.append(rng.normal(size=(mu_n, DESC_DIM)))
        rep.append(np.zeros(mu_n, bool))
        self.xy = np.vstack(pos)
        self.desc = np.vstack(dsc)
        self.desc /= np.linalg.norm(self.desc, axis=1, keepdims=True)
        self.is_rep = np.concatenate(rep)
        m = len(self.xy)
        self.pts = np.c_[self.xy, self.h(self.xy[:, 0], self.xy[:, 1])]
        b = 4.0                                         # concentración de la distribución Beta de la saliencia
        mu = np.clip(spec.sal_mean, 0.02, 0.98)
        self.sal = rng.beta(mu * b, (1 - mu) * b, m)
        if getattr(self, '_rep_sal', None) is not None:
            nr = len(self._rep_sal)
            self.sal[:nr] = np.clip(self._rep_sal + 0.05 * rng.normal(size=nr), 0, 1)
        self.tree = cKDTree(self.xy)

    @staticmethod
    def _ab(mu, b=4.0):
        mu = float(np.clip(mu, 0.02, 0.98)); return mu * b, (1 - mu) * b

    # --- relieve --------------------------------------------------------------------------------
    def h(self, x, y):
        """Altura (interpolación bilineal del mapa)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        fi = np.clip((x + self.half) / self.spec.res - 0.5, 0, self.n - 1.001)
        fj = np.clip((y + self.half) / self.spec.res - 0.5, 0, self.n - 1.001)
        i, j = fi.astype(int), fj.astype(int)
        a, b = fi - i, fj - j
        H = self.H
        return (H[i, j] * (1 - a) * (1 - b) + H[i + 1, j] * a * (1 - b) + H[i, j + 1] * (1 - a) * b + H[i + 1, j + 1] * a * b)

    def grad(self, x, y, e=0.05):
        return ((self.h(x + e, y) - self.h(x - e, y)) / (2 * e), (self.h(x, y + e) - self.h(x, y - e)) / (2 * e))

    def within(self, p, r):
        """Índices de los puntos de referencia a distancia < r de p (xy)."""
        return np.array(self.tree.query_ball_point(np.asarray(p, float)[:2], r), dtype=int)
