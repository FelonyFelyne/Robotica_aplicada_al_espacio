"""Largo alcance: saltos de dos impulsos en V-bar y su error sobre la dinámica kepleriana no lineal."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from capture.orbit import mean_motion, RE, cw_propagate
from capture.rendezvous import hop_plan, hop_nonlinear_miss, dv_vs_time

n = mean_motion(RE + 400e3); T = 2 * np.pi / n
print(f"órbita de 400 km: n = {n:.6e} rad/s, período = {T / 60:.1f} min")
plan = hop_plan([-1000.0, -100.0, -15.0], [T / 2, T / 4], n)
for h in plan:
    print(f"salto {h['de']:.0f} -> {h['a']:.0f} m en {h['T'] / 60:.1f} min: dv1 = {h['dv1']:.3f}, dv2 = {h['dv2']:.3f}, total {h['dv']:.3f} m/s")
print(f"total: {sum(h['dv'] for h in plan):.3f} m/s en {sum(h['T'] for h in plan) / 60:.0f} min")
print("error de llegada con el modelo no lineal [m]:", round(hop_nonlinear_miss(-1000, -100, T / 2), 3), round(hop_nonlinear_miss(-100, -15, T / 4), 4))
print("elipse relativa 2:1 sin deriva (x0 = 100 m): y tras un período =", cw_propagate(np.array([100.0, 0, 0]), np.array([0, -2 * n * 100.0, 0]), n, T)[0].round(6))
