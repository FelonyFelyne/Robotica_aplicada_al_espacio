"""Pruebas numéricas del paquete swarm.  Ejecutar:  python -m pytest -q   (o)   python tests/test_swarm.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from swarm import graphs as G
from swarm.consensus import *
from swarm.coverage import make_grid, density_gauss, coverage_cost, lloyd_step, voronoi_labels
from swarm.avoidance import go_to, safety_filter
from swarm.allocation import cost_matrix, hungarian, auction, total_cost
from swarm.transport import grasp_matrix, wrench_rank, transport_time, max_accel, required_force, robots_needed
from swarm.mission import run_mission, scenario
from swarm.agent import AgentParams


def test_laplaciano_propiedades():
    rng = np.random.default_rng(0)
    for A in (G.line(7), G.ring(7), G.grid(3, 3), G.knn(rng.uniform(0, 10, (9, 2)), 3), G.complete(6)):
        L = G.laplacian(A)
        assert np.allclose(L, L.T) and np.allclose(L @ np.ones(len(A)), 0)
        assert np.linalg.eigvalsh(L).min() > -1e-10 and G.is_connected(A)


def test_lambda2_formulas_cerradas():
    N = 9
    assert abs(G.lambda2(G.complete(N)) - N) < 1e-9
    assert abs(G.lambda2(G.ring(N)) - 2 * (1 - np.cos(2 * np.pi / N))) < 1e-9
    assert abs(G.lambda2(G.line(N)) - 2 * (1 - np.cos(np.pi / N))) < 1e-9


def test_conectividad_y_componentes():
    A = G.adjacency_disc([[0, 0], [1, 0], [10, 0], [11, 0]], 2.0)
    assert G.components(A) == 2 and not G.is_connected(A) and G.lambda2(A) < 1e-9


def test_consenso_converge_al_promedio_y_tasa_teorica():
    rng = np.random.default_rng(1); N = 9; x0 = rng.normal(size=(N, 2)) * 5
    for A in (G.ring(N), G.grid(3, 3)):
        eps = 0.9 / A.sum(axis=1).max(); tr = run_consensus(x0, A, eps, 400)
        assert np.allclose(tr[-1], x0.mean(axis=0), atol=1e-9)            # el promedio se conserva
        d = np.array([disagreement(x) for x in tr]); k = np.arange(len(d)); sel = (k > 5) & (k < 80) & (d > 1e-9)
        rho = np.exp(np.polyfit(k[sel], np.log(d[sel]), 1)[0])
        assert abs(rho - contraction_factor(A, eps)) < 0.01


def test_consenso_inestable_si_eps_supera_el_limite():
    A = G.ring(9); eps = 1.2 * max_stable_eps(A); x0 = np.random.default_rng(2).normal(size=(9, 2))
    tr = run_consensus(x0, A, eps, 200)
    assert disagreement(tr[-1]) > disagreement(tr[0])


def test_consenso_con_fallos_de_enlaces_sigue_convergiendo():
    A = G.grid(3, 3); x0 = np.random.default_rng(3).normal(size=(9, 2)) * 5
    tr = run_consensus(x0, A, 0.2, 800, p_fail=0.4, rng=np.random.default_rng(4))
    assert disagreement(tr[-1]) < 1e-3 and np.allclose(tr[-1].mean(axis=0), x0.mean(axis=0), atol=1e-9)


def test_formacion_converge_con_saturacion_de_paso():
    N = 6; ang = np.arange(N) * 2 * np.pi / N; d = 3.0 * np.column_stack([np.cos(ang), np.sin(ang)])
    x0 = np.array([8.0, 8.0]) + np.random.default_rng(3).normal(size=(N, 2)) * 1.5
    tr = run_formation(x0, G.ring(N), d, 0.3, 300, smax=0.3)
    e = (tr[-1] - d); assert np.abs(e - e.mean(axis=0)).max() < 1e-6
    assert np.max(np.linalg.norm(np.diff(tr, axis=0), axis=2)) <= 0.3 + 1e-9


def test_formacion_con_lider_fijo_queda_anclada():
    N = 6; ang = np.arange(N) * 2 * np.pi / N; d = 3.0 * np.column_stack([np.cos(ang), np.sin(ang)])
    site = np.array([20.0, 12.0]); x0 = np.array([8.0, 8.0]) + np.random.default_rng(3).normal(size=(N, 2))
    x0[0] = site + d[0]
    tr = run_formation(x0, G.complete(N), d, 0.15, 400, smax=0.3, fixed=(0,))
    assert np.allclose(tr[-1].mean(axis=0), site, atol=1e-6)


def test_lloyd_reduce_el_coste_y_mejora_a_la_malla_regular():
    Q, dA, phi, X0 = scenario(); X = X0.copy(); H = [coverage_cost(X, Q, phi, dA)]
    for _ in range(60):
        X, _ = lloyd_step(X, Q, phi, 0.5, 0.3); H.append(coverage_cost(X, Q, phi, dA))
    assert np.all(np.diff(H) <= 1e-9 * H[0]) and H[-1] < 0.2 * H[0]
    assert len(set(voronoi_labels(Q, X))) == len(X)                           # todas las celdas tienen área


def test_filtro_de_seguridad_mantiene_separacion_en_intercambio_circular():
    p = AgentParams(); N = 8; ang = np.arange(N) * 2 * np.pi / N
    X0 = 8 * np.column_stack([np.cos(ang), np.sin(ang)]) + 15; G_ = 30 - X0
    tr = go_to(X0, G_, 400, smax=p.step, d_hard=p.d_safe, d_soft=1.2 * p.d_safe, swirl=0.5)
    sep = min((np.linalg.norm(x[:, None] - x[None], axis=2) + np.eye(N) * 1e9).min() for x in tr)
    assert sep >= p.d_safe - 1e-6 and np.linalg.norm(tr[-1] - G_, axis=1).max() < 0.3


def test_subasta_cumple_la_cota_del_optimo():
    rng = np.random.default_rng(7)
    for _ in range(60):
        X = rng.uniform(0, 30, (9, 2)); S = rng.uniform(0, 30, (6, 2)); C = cost_matrix(X, S)
        opt = total_cost(C, hungarian(C))
        for eps in (0.5, 0.05):
            a, _, _ = auction(C, eps)
            assert len(set(j for j in a if j >= 0)) == 6                       # tareas distintas y todas cubiertas
            assert opt - 1e-9 <= total_cost(C, a) <= opt + 9 * eps + 1e-9


def test_hungarian_es_optimo_frente_a_fuerza_bruta():
    import itertools
    rng = np.random.default_rng(8); C = rng.uniform(0, 10, (5, 5))
    best = min(sum(C[i, p[i]] for i in range(5)) for p in itertools.permutations(range(5)))
    assert abs(total_cost(C, hungarian(C)) - best) < 1e-9


def test_transporte_rango_y_tiempo():
    pts = [[1.0, 0, 0], [-0.5, 0.87, 0], [-0.5, -0.87, 0]]
    r = [wrench_rank(grasp_matrix(pts[:k], np.zeros(3))) for k in (1, 2, 3)]
    assert r == [3, 5, 6]
    assert wrench_rank(grasp_matrix([[1.0, 0, 0], [0, 0, 0], [-1.0, 0, 0]], np.zeros(3))) == 5     # colineales
    assert abs(transport_time(500, 4, 40, 5.0) - 2 * np.sqrt(5.0 / max_accel(500, 4, 40))) < 1e-12
    p = AgentParams()
    assert transport_time(500, 4, 40, 5.0, p.v_mean) == 5.0 / p.v_mean                       # la marcha limita, no la fuerza
    assert robots_needed(500, p.v_mean, p.cycle_time, 40) == 3 and robots_needed(200000, p.v_mean, p.cycle_time, 40) == 7


def test_mision_completa_y_resiliente_a_fallos():
    base = run_mission(fail_cycle=None); fa = run_mission(fail_cycle=5)
    assert base["arrived"] and base["sites_done"] == 6 and base["sep_min"] >= base["params"].d_safe - 1e-6
    assert fa["arrived"] and fa["sites_done"] == 6 and len(fa["fail_ids"]) == 2
    assert fa["cC"] >= base["cC"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK  ", name)
