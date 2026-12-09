"""Aproximación final: sincronización de traslación y actitud con un objetivo en rotación libre."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from capture.chaser import simulate_final_approach, capture_metrics, ChaserParams
from capture.target import Target, invariants
from capture.contact import contact_impulse, max_tumble_rate

T = Target(); w0 = np.array([0.02, 0.03, 0.045])
print(f"giro del objetivo: {np.degrees(np.linalg.norm(w0)):.2f} °/s;  T = {invariants(T.I, w0)[0]:.2f} J,  |H| = {invariants(T.I, w0)[1]:.1f} N m s")
s = simulate_final_approach(T, w0); m = capture_metrics(s)
print("captura posible:", m["ok"], "| error de posición %.1f cm, velocidad relativa %.1f mm/s, actitud %.3f°, velocidad angular %.5f °/s" % (100 * m["pos"], 1000 * m["vel"], m["att"], m["rate"]))
print("Δv = %.2f m/s, empuje máximo %.0f N, pasos saturados %.1f %%, distancia mínima al CdM del objetivo %.2f m" % (s["dv"], np.linalg.norm(s["u"], axis=1).max(), 100 * s["sat_frac"], s["dist_cm"].min()))
print("impulso de contacto sincronizado: %.2f N·s" % contact_impulse(1000, 1500, s["tip_vrel"][-1]))
rho = 5.0
for F in (20, 40, 80):
    print(f"con {F} N el giro máximo sincronizable es {np.degrees(max_tumble_rate(F, 1000, rho)):.1f} °/s")
for k in (1.0, 2.0, 3.0):
    mm = capture_metrics(simulate_final_approach(T, w0 * k, cp=ChaserParams(F_max=40.0)))
    print(f"giro × {k}: captura posible = {mm['ok']}")
