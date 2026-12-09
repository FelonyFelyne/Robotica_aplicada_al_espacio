# Capítulo 6 · Asignación dinámica de tareas ante fallos en un enjambre

Código de apoyo del capítulo 6 del libro *Robótica aplicada al espacio*. Modelo didáctico (parámetros inventados) de ocho robots
con sensores heterogéneos y batería limitada que muestrean, sostienen puestos de relevo de señal y recargan, y de cuatro políticas de
asignación que reaccionan —o no— cuando un robot pierde un sensor, capacidad de batería o la radio.

Solo necesita Python 3.10+, NumPy y Matplotlib (`pip install -r requirements.txt`).

## Estructura

```
swarm/
  world.py        terreno en rejilla, Dijkstra con listas planas, caminos
  models.py       Params, Robot, Task, Charger, Fault
  planning.py     eval_route (energía + recarga automática), inserción óptima, poda
  allocators.py   greedy_auction (SSI), central_ls (referencia), cbba (consenso por paquetes)
  policies.py     static, greedy, central, cbba (componentes conexas del grafo de radio)
  sim.py          simulador: movimiento, energía, cargadores, relevos, rescate, fallos, detección
  scenario.py     escenario de 4 h, 8 robots, 36 muestras, 3 puestos de relevo; generador de fallos
scripts/
  montecarlo.py        experimentos Monte Carlo (~8 min con 2 núcleos) -> figuras/mc.json
  generar_figuras.py   figuras 1-12 y figuras/resultados.json (las 6-8, 10 y 11 necesitan mc.json)
tests/test_swarm.py    19 pruebas (pytest -q)
figuras/               PNG de 200 dpi
```

## Uso rápido

```python
from swarm import make_scenario, random_faults, Sim, make_policy, Fault
import numpy as np

sc = make_scenario(seed=3)
faults = [Fault(3000, 0, "leak", 40.0), Fault(4500, 2, "drill"), Fault(6000, 5, "radio")]
for pol in ("static", "greedy", "cbba", "central"):
    r = Sim(make_scenario(3), make_policy(pol), faults).run()
    print(pol, round(r.value), r.done, r.recovery)
```

Fallos posibles: `drill`, `spectro`, `camera`, `radio` (pérdida de capacidad), `fade` (la capacidad de la batería queda en
`param`·E_max) y `leak` (consumo extra de `param` W). Los fallos aleatorios se generan con `random_faults(rng, k, T, n_robots)`.

## Parámetros

Todo lo físico está en `swarm.models.Params` (velocidad, potencias, batería, alcance de radio, descuento temporal, retrasos de
detección). Cambia `Params(comm_range=100.0)` y pásalo a `make_scenario(seed, params=...)` para estudiar otro alcance.

## Autoría y licencia

© 2026 **Alejandro Varela** · Redes: **@alejandro.varela.scifi**

Este código se distribuye bajo la **licencia MIT** (véase el archivo [`LICENSE`](../LICENSE) en la raíz del repositorio).
Forma parte del repositorio de código del libro *Robótica aplicada al espacio: modelos que se pueden ejecutar, verificar y romper*.
Todos los parámetros son didácticos (inventados); no es software de vuelo.
