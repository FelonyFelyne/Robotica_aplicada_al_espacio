# Capítulo 7 · Odometría visual y estimación de pose en terrenos repetitivos y poco texturizados

Simulador didáctico (Python/NumPy/SciPy) de un rover sin GPS que estima su pose SE(2) con:
cámara estéreo (puntos de referencia + descriptores), sensor de profundidad (ICP punto-a-plano), odometría de ruedas +
giróscopo, fusión en forma de información y un grafo de poses con cierres de lazo robustos.

## Estructura
- `vo/transforms.py` SO(3)/SE(3)/SE(2) · `vo/terrain.py` mapa de alturas y puntos de referencia (4 clases) · `vo/sensors.py` estéreo, profundidad, ruedas/giróscopo
- `vo/frontend.py` asociación (sin guía / guiada), Kabsch+RANSAC, ICP, información · `vo/fusion.py` fusión, integración, NEES
- `vo/posegraph.py` grafo SE(2), compuerta χ², DCS · `vo/sim.py` simulación completa y métricas
- `tests/test_vo.py` 25 pruebas · `scripts/montecarlo.py` experimentos E1–E5 · `scripts/generar_figuras.py` figuras 1–11

## Uso
```
pip install -r requirements.txt
python -m pytest -q
python scripts/montecarlo.py 8        # ~25-40 min con 2 núcleos; escribe figuras/resultados_mc.json
python scripts/generar_figuras.py     # 1..11 (también: generar_figuras.py 4 7)
```
Ejemplo mínimo:
```python
from vo.sim import SimCfg, run
r = run(SimCfg(terrain="dunas", mode="fusion", guided=True, seed=0))
print(r["metrics"])
```
Modos: `odom`, `vo`, `icp`, `fusion`. Terrenos: `rocoso`, `dunas`, `regolito`, `mixto`.

## Advertencia
Parámetros y modelos de ruido son didácticos, no calibrados con hardware real. Los descriptores son sintéticos
(la repetición se modela copiando plantillas con una pequeña dispersión); no se procesan imágenes reales.

## Autoría y licencia

© 2026 **Alejandro Varela** · Redes: **@alejandro.varela.scifi**

Este código se distribuye bajo la **licencia MIT** (véase el archivo [`LICENSE`](../LICENSE) en la raíz del repositorio).
Forma parte del repositorio de código del libro *Robótica aplicada al espacio: modelos que se pueden ejecutar, verificar y romper*.
Todos los parámetros son didácticos (inventados); no es software de vuelo.
