"""Consenso con enlaces intermitentes y formación hexagonal con un líder anclado."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from swarm import graphs as G
from swarm.consensus import run_consensus, run_formation, disagreement, contraction_factor, max_stable_eps

A = G.grid(3, 3); eps = 0.9 / A.sum(axis=1).max()
print(f"malla 3x3: lambda2 = {G.lambda2(A):.3f}, eps = {eps:.3f} (máx. estable {max_stable_eps(A):.3f}), factor teórico = {contraction_factor(A, eps):.4f}")
x0 = np.random.default_rng(0).uniform(0, 24, (9, 2))
for p in (0.0, 0.3, 0.6):
    tr = run_consensus(x0, A, eps, 600, p_fail=p, rng=np.random.default_rng(1))
    d = np.array([disagreement(x) for x in tr]); print(f"fallo de enlaces p={p}: {int(np.argmax(d < 0.01))} ciclos hasta desacuerdo < 1 cm; el promedio se conserva: {np.allclose(tr[-1].mean(axis=0), x0.mean(axis=0))}")

N = 6; ang = np.arange(N) * 2 * np.pi / N; d = 3.0 * np.column_stack([np.cos(ang), np.sin(ang)])
site = np.array([20.0, 12.0]); x0 = np.array([8.0, 8.0]) + np.random.default_rng(3).normal(size=(N, 2)); x0[0] = site + d[0]
tr = run_formation(x0, G.complete(N), d, 0.15, 400, smax=0.3, fixed=(0,))
print("centro de la formación con el líder anclado:", tr[-1].mean(axis=0).round(3), "(sitio:", site, ")")
