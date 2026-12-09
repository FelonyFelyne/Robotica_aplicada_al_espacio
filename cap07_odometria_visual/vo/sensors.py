"""Sensores simulados: cámara estéreo, sensor de profundidad (rayos sobre el mapa de alturas), odometría de ruedas + giróscopo.

Convención de ejes (cuerpo B y sensor S): x adelante, y izquierda, z arriba. El sensor está montado en
T_BS = (R_y(inclinación), (0.35, 0, 1.0)) con inclinación hacia abajo de 25°. El cuerpo B tiene su origen en el punto de contacto
con el suelo bajo el centro del rover.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .transforms import rpy_to_R, hom, rot_y, wrap

MOUNT_PITCH = np.deg2rad(25.0)
MOUNT_POS = np.array([0.35, 0.0, 1.0])
T_BS = hom(rot_y(MOUNT_PITCH), MOUNT_POS)


def body_pose(terr, x, y, yaw):
    """T_WB de un rover que apoya sobre el terreno: altura h(x, y); balanceo y cabeceo siguen la pendiente local.

    Cabeceo positivo = morro hacia abajo (R = Rz Ry Rx)."""
    gx, gy = terr.grad(x, y)
    c, s = np.cos(yaw), np.sin(yaw)
    g_fwd, g_left = gx * c + gy * s, -gx * s + gy * c
    pitch, roll = -np.arctan(g_fwd), np.arctan(g_left)
    R = rpy_to_R(roll, pitch, yaw)
    return hom(R, [x, y, float(terr.h(x, y))]), roll, pitch


@dataclass
class StereoCfg:
    f: float = 480.0
    w: int = 640
    h: int = 480
    baseline: float = 0.25
    sig_u: float = 0.3            # ruido de detección [px]
    sig_d: float = 0.25           # ruido de disparidad [px]
    zmin: float = 1.0
    zmax: float = 10.0
    sig_desc: float = 0.06        # ruido por elemento del descriptor
    det_thr: float = 0.45         # umbral de detección sobre la saliencia (decae con la distancia)
    det_noise: float = 0.06


class Stereo:
    """Cámara estéreo con detección de puntos de referencia. `observe` devuelve los puntos 3D medidos en el marco S."""

    def __init__(self, cfg: StereoCfg | None = None):
        self.c = cfg or StereoCfg()

    def sigmas(self, P):
        """Desviación típica (x_prof, y, z) de un punto medido en S: propagación del ruido de disparidad y de píxel."""
        c = self.c
        x = P[:, 0]
        sx = x ** 2 * c.sig_d / (c.f * c.baseline)
        sl = np.sqrt(((x * c.sig_u / c.f) ** 2)[:, None] + ((P[:, 1:] / x[:, None]) * sx[:, None]) ** 2)
        return np.c_[sx, sl]

    def observe(self, terr, T_WS, rng):
        c = self.c
        R, t = T_WS[:3, :3], T_WS[:3, 3]
        idx = np.array(terr.tree.query_ball_point(t[:2], c.zmax + 1.5), dtype=int)
        if len(idx) == 0:
            return self._empty()
        Ps = (terr.pts[idx] - t) @ R                        # R^T (p - t)
        x = Ps[:, 0]
        ok = (x > c.zmin) & (x < c.zmax)
        Ps, idx, x = Ps[ok], idx[ok], x[ok]
        u = c.w / 2 - c.f * Ps[:, 1] / x
        v = c.h / 2 - c.f * Ps[:, 2] / x
        ok = (u > 0) & (u < c.w) & (v > 0) & (v < c.h)
        Ps, idx, x, u, v = Ps[ok], idx[ok], x[ok], u[ok], v[ok]
        # detección: depende de la saliencia (repetible entre cuadros) y decae con la distancia
        score = terr.sal[idx] * (1 - 0.3 * x / c.zmax) + c.det_noise * rng.normal(size=len(idx))
        ok = score > c.det_thr
        Ps, idx, x, u, v = Ps[ok], idx[ok], x[ok], u[ok], v[ok]
        n = len(idx)
        if n == 0:
            return self._empty()
        d = c.f * c.baseline / x + c.sig_d * rng.normal(size=n)
        d = np.maximum(d, 0.2)
        xm = c.f * c.baseline / d
        um, vm = u + c.sig_u * rng.normal(size=n), v + c.sig_u * rng.normal(size=n)
        P = np.c_[xm, -(um - c.w / 2) * xm / c.f, -(vm - c.h / 2) * xm / c.f]
        sg = self.sigmas(P)
        sig = np.sqrt((sg[:, 0] ** 2 + sg[:, 1] ** 2 + sg[:, 2] ** 2) / 3.0)      # σ isótropa equivalente
        D = terr.desc[idx] + c.sig_desc * rng.normal(size=(n, terr.desc.shape[1]))
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        return dict(P=P, sig=sig, desc=D, idx=idx, n=n)

    @staticmethod
    def _empty():
        return dict(P=np.zeros((0, 3)), sig=np.zeros(0), desc=np.zeros((0, 16)), idx=np.zeros(0, int), n=0)


@dataclass
class DepthCfg:
    naz: int = 48
    nel: int = 32
    fov_az: float = np.deg2rad(60.0)
    fov_el: float = np.deg2rad(48.0)
    rmin: float = 0.5
    rmax: float = 8.0
    step: float = 0.1
    sig0: float = 0.005
    sig1: float = 0.002
    nstride: int = 1
    smooth: bool = True


class DepthSensor:
    """Sensor de profundidad (tipo ToF/LiDAR de matriz): lanza rayos contra el mapa de alturas con ruido σ_r = σ0 + σ1·r."""

    def __init__(self, cfg: DepthCfg | None = None):
        self.c = cfg or DepthCfg()
        c = self.c
        az = np.linspace(-c.fov_az / 2, c.fov_az / 2, c.naz)
        el = np.linspace(-c.fov_el / 2, c.fov_el / 2, c.nel)
        A, E = np.meshgrid(az, el, indexing="ij")
        d = np.stack([np.ones_like(A), np.tan(A), np.tan(E)], -1)
        self.dirs = d / np.linalg.norm(d, axis=-1, keepdims=True)         # (naz, nel, 3) en S
        self.r = np.arange(c.rmin, c.rmax, c.step)

    def scan(self, terr, T_WS, rng):
        """Devuelve puntos (N×3) y normales (N×3) en S, más la máscara de rayos válidos y la malla de rangos."""
        c = self.c
        R, t = T_WS[:3, :3], T_WS[:3, 3]
        dw = self.dirs.reshape(-1, 3) @ R.T                               # (M, 3) en W
        pts = t[None, None, :] + self.r[None, :, None] * dw[:, None, :]    # (M, K, 3)
        hh = terr.h(pts[..., 0], pts[..., 1])
        below = pts[..., 2] < hh
        hit = below.any(1)
        k = np.argmax(below, 1)
        k0 = np.maximum(k - 1, 0)
        m = np.arange(len(k))
        f0 = pts[m, k0, 2] - hh[m, k0]
        f1 = pts[m, k, 2] - hh[m, k]
        w = np.where(f0 - f1 > 1e-9, f0 / np.maximum(f0 - f1, 1e-9), 1.0)
        rr = self.r[k0] + np.clip(w, 0, 1) * (self.r[k] - self.r[k0])
        hit &= k > 0                                                      # un impacto en el primer paso no es fiable
        rr = rr + (c.sig0 + c.sig1 * rr) * rng.normal(size=len(rr))
        rng_img = np.where(hit, rr, np.nan).reshape(c.naz, c.nel)
        P = self.dirs * rng_img[..., None]                                # (naz, nel, 3), NaN donde no hay impacto
        # normales: ajuste de plano por mínimos cuadrados en una ventana (2q+1)² de la imagen de rangos
        q = self.c.nstride
        nA, nE = c.naz, c.nel
        fin = np.isfinite(P).all(-1)
        N = np.full_like(P, np.nan)
        Cc = P
        good = np.zeros((nA, nE), bool)
        if nA > 2 * q and nE > 2 * q:
            W = np.stack([P[a:nA - 2 * q + a, b:nE - 2 * q + b] for a in range(2 * q + 1) for b in range(2 * q + 1)], 0)
            F = np.stack([fin[a:nA - 2 * q + a, b:nE - 2 * q + b] for a in range(2 * q + 1) for b in range(2 * q + 1)], 0).all(0)
            Rg = np.stack([rng_img[a:nA - 2 * q + a, b:nE - 2 * q + b] for a in range(2 * q + 1) for b in range(2 * q + 1)], 0)
            F &= (np.nanmax(np.where(np.isfinite(Rg), Rg, -1e9), 0) - np.nanmin(np.where(np.isfinite(Rg), Rg, 1e9), 0)) < 0.6      # descarta bordes de oclusión
            W = np.where(np.isfinite(W), W, 0.0)
            mu = W.mean(0)
            Dm = W - mu
            C = np.einsum("kabi,kabj->abij", Dm, Dm)
            C = np.where(F[..., None, None], C, np.eye(3))
            _, V = np.linalg.eigh(C)
            nrm = V[..., 0]                                           # autovector de menor autovalor
            cen = np.zeros_like(good)
            cen[q:nA - q, q:nE - q] = F
            N[q:nA - q, q:nE - q] = nrm
            Cc = np.full_like(P, np.nan); Cc[q:nA - q, q:nE - q] = mu
            good = cen
        flip = (N * self.dirs).sum(-1, keepdims=True) > 0                 # que apunten hacia el sensor
        N = np.where(flip, -N, N)
        good &= np.isfinite(P).all(-1) & np.isfinite(N).all(-1)
        Q = Cc if self.c.smooth else P                                      # centroides de ventana: reducen el ruido
        return dict(P=Q[good], N=N[good], n=int(good.sum()))


@dataclass
class OdomCfg:
    gyro_bias: float = np.deg2rad(0.012)     # sesgo del giróscopo [rad/s] (típico por carrera)
    gyro_sig: float = np.deg2rad(0.05)       # ruido por paso [rad]
    lat_sig: float = 0.02                    # deslizamiento lateral (fracción de la distancia)
    v: float = 0.5                           # velocidad [m/s]
    # lo que *cree* el filtro (ruido blanco sin sesgo)
    believed_scale: float = 0.03
    believed_lat: float = 0.02
    believed_psi: float = np.deg2rad(0.08)


class WheelGyro:
    """Odometría de ruedas con deslizamiento (sesgo por carrera + ruido por paso) y giróscopo con sesgo."""

    def __init__(self, spec, rng, cfg: OdomCfg | None = None):
        self.c = cfg or OdomCfg()
        self.spec = spec
        self.bias = spec.slip_bias * (1 + 0.25 * rng.normal())
        self.gbias = self.c.gyro_bias * rng.normal()
        self.rng = rng

    def measure(self, d_true):
        """d_true = (dx, dy, dψ) verdadero en el marco previo. Devuelve el incremento medido y su covarianza *creída*."""
        c, rng = self.c, self.rng
        dx, dy, dpsi = d_true
        s = float(np.hypot(dx, dy))
        s_m = s * (1 + self.bias + self.spec.slip_sigma * rng.normal())
        lat = s * c.lat_sig * rng.normal()
        dpsi_m = dpsi + self.gbias * s / c.v + c.gyro_sig * rng.normal()
        # reconstrucción por arco con el rumbo medido
        mx, my = s_m * np.cos(dpsi_m / 2) - lat * np.sin(dpsi_m / 2), s_m * np.sin(dpsi_m / 2) + lat * np.cos(dpsi_m / 2)
        d = np.array([mx, my, dpsi_m])
        sx = c.believed_scale * s_m + 0.005
        sy = c.believed_lat * s_m + 0.005
        sp = c.believed_psi
        # la covarianza creída: errores de escala, lateral y de rumbo (el rumbo desplaza el punto final ~ s/2 · σψ)
        Sig = np.diag([sx ** 2, sy ** 2 + (0.5 * s_m * sp) ** 2, sp ** 2])
        return d, Sig
