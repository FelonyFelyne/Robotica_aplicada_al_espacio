# Capítulo 5 · Control de enjambres de robots para minería y construcción

Proyecto Python/NumPy que acompaña al capítulo 5 del libro *Robótica aplicada al espacio* (el paquete conserva su nombre original `swarm`).
Es un **diseño original y didáctico**: tamaños, alcances de radio, ganancias y fuerzas son parámetros inventados.
Cada robot es un TM-3 (RT-3) del capítulo 2 abstraído a un agente: paso de 0,30 m por ciclo de marcha de 15 s.

## Puesta en marcha en PyCharm
1. *File ▸ Open…* y elige la carpeta `cap05_control_enjambres`.
2. *Settings ▸ Project ▸ Python Interpreter ▸ Add Interpreter ▸ Virtualenv* (Python 3.10+).
3. En la terminal de PyCharm: `pip install -r requirements.txt` (SciPy se usa sólo en el algoritmo Húngaro).
4. Clic derecho sobre la carpeta del proyecto ▸ *Mark Directory as ▸ Sources Root*.
5. Ejecuta `scripts/ejemplo_consenso_formacion.py` y `scripts/ejemplo_mision.py`, y después `scripts/generar_figuras.py` (crea `figuras/*.png`, unos 15 s).
6. Pruebas: clic derecho en `tests/test_swarm.py` ▸ *Run 'pytest in test_swarm'* (o `python tests/test_swarm.py`).
7. `python scripts/metricas.py` imprime las cifras que se citan en el capítulo.

## Estructura
| Archivo | Contenido |
|---|---|
| `swarm/agent.py` | Parámetros del RT-3 como agente: paso, ciclo, huella, alcance de radio, separación mínima |
| `swarm/graphs.py` | Grafo de disco, Laplaciano, conectividad algebraica λ₂, componentes, topologías, pesos de Metropolis |
| `swarm/consensus.py` | Consenso discreto, ganancia máxima estable, fallos de enlaces, formación por desplazamientos con líderes fijos |
| `swarm/coverage.py` | Cobertura de Lloyd (Voronoi sobre malla), densidad gaussiana, coste de localización |
| `swarm/avoidance.py` | Campo potencial con giro (swirl) y filtro de seguridad lineal que garantiza la separación mínima |
| `swarm/allocation.py` | Asignación de tareas: Húngaro (óptimo) y subasta de Bertsekas (cota n·ε) |
| `swarm/transport.py` | Matriz de agarre, robots necesarios (rango y fuerza), tiempo de traslado |
| `swarm/mission.py` | Misión integrada: despliegue → asignación → tránsito → perforación, con averías y sitios bloqueados |
| `scripts/` | `ejemplo_consenso_formacion.py`, `ejemplo_mision.py`, `generar_figuras.py`, `metricas.py` |
| `tests/` | 14 verificaciones numéricas (λ₂ en forma cerrada, tasa de consenso, Lloyd, filtro de seguridad, subasta, Húngaro, transporte, misión) |

## Convenciones
* Tiempo discreto: **un paso = un ciclo de marcha** (15 s). Posiciones en el plano de la superficie, en metros.
* Separación mínima entre centros: 2,5 m (huella de 1,2 m por robot, más 10 cm).
* Averías: el robot queda inmóvil como obstáculo; los sitios a menos de la separación mínima se declaran bloqueados.

## Cómo ampliar
* Roles distintos (exploradores, perforadores, relevos de radio) y reasignación íntegramente por subasta.
* Retardos y pérdida de mensajes con memoria en `consensus.drop_links`.
* Superficies curvas y mapas con obstáculos; planificadores con garantía de llegada.
* Acoplar el paso de marcha con la cinemática del capítulo 2 (`rt3.gait.max_step`) para tener `step` por dirección.

## Autoría y licencia

© 2026 **Alejandro Varela** · Redes: **@alejandro.varela.scifi**

Este código se distribuye bajo la **licencia MIT** (véase el archivo [`LICENSE`](../LICENSE) en la raíz del repositorio).
Forma parte del repositorio de código del libro *Robótica aplicada al espacio: modelos que se pueden ejecutar, verificar y romper*.
Todos los parámetros son didácticos (inventados); no es software de vuelo.
