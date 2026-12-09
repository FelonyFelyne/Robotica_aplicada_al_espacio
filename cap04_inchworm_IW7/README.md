# Capítulo 4 · IW-7 — Cinemática de un robot tipo oruga geométrica (inchworm) para ensamblar estructuras cúbicas

Base de código en Python/NumPy que acompaña al capítulo 4 del libro *Robótica aplicada al espacio*
(«Cinemática de un robot tipo inchworm de 7 GDL»). Todo el código es didáctico: las dimensiones, masas y límites son
parámetros inventados, no corresponden a ningún robot real.

## Qué modela
* Un brazo **simétrico 7R** (hombro esférico + codo + muñeca esférica) con un módulo de agarre en cada extremo.
* Una **red de cubos** de arista 0,5 m cuyos vértices son los nodos de anclaje (cada nodo tiene un puerto por cada cara expuesta, con 4 giros de 90°).
* **Cinemática directa**, **Jacobiano**, **IK analítica con ángulo de brazo ψ** (8 soluciones por ψ) e **inversión de la cadena** para alternar el agarre.
* **Marcha por agarres alternos** sobre caras planas, esquinas convexas y esquinas cóncavas.
* **Recoger y colocar cubos** (24 orientaciones de agarre) y mapa de celdas alcanzables.
* **Estructura flotante** en microgravedad (Jacobiano generalizado y reacción).
* **IK numérica DLS** (amortiguamiento fijo y adaptativo) y su comparación con la analítica.
* **Dinámica de Newton-Euler** recursiva (pares, M(q), cargas en el anclaje) y **fuerzas de agarre** (precarga mínima con fricción).

## Instalación (PyCharm o terminal)
```
python -m venv .venv && source .venv/bin/activate     # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
En PyCharm: *File ▸ Open* sobre esta carpeta, intérprete = `.venv`, y marca la carpeta como *Sources Root* si hace falta.

## Uso
| Comando | Qué hace | Tiempo aprox. |
|---|---|---|
| `python tests/test_iw7.py` (o `python -m pytest -q`) | 24 pruebas numéricas | 15 s |
| `python scripts/ejemplo_basico.py` | acopla, da un paso y alterna el agarre | 3 s |
| `python scripts/ejemplo_ciclo_ensamblaje.py` | recoger → colocar → acoplar → alternar | 10 s |
| `python scripts/generar_figuras.py` | las 13 figuras del capítulo en `figuras/` + `resultados.json` | ~1 min |
| `python scripts/generar_figuras.py 5 8` | solo las figuras 5 y 8 | |

## Estructura
```
iw7/
  transforms.py   SO(3), SE(3), DH, Euler ZYZ, grupo de rotaciones del cubo, slerp (reutiliza el código del capítulo 3, RT-4)
  arm.py          Arm / ArmParams: FK, Jacobiano, IK con ψ, ángulo de brazo, inversión de cadena, masas puntuales
  lattice.py      CubeLattice, Port: nodos, puertos, poses de acoplamiento, colisiones, masa e inercia
  robot.py        IW7: agarre doble (cadena cerrada), alternar agarre (swap_base), holgura con la estructura
  gait.py         arco de compás, planificación por programación dinámica sobre ψ, step(), walk()
  assembly.py     24 agarres del cubo, alcanzabilidad, pick_and_place()
  dynamics.py     FloatingStructure: estructura libre + brazo, J* y reacción
  ik_numeric.py   ik_dls (fija/adaptativa), reinicios, branch_of, compare_random, track_dls
  newton_euler.py LinkDynamics, inverse_dynamics (RNEA), mass_matrix, forward_dynamics, JointTraj, evaluate_motion
  grasp.py        required_preload, pad_loads, cube_wrench_on_gripper, preload_history
  schematic.py    esquema cinemático simplificado (fondo oscuro)
  plotting.py     utilidades de dibujo
scripts/  tests/  figuras/
```

## Convenciones
* Metros y radianes. Mundo con +z hacia arriba. Celda (i,j,k) = cubo [i,i+1]×[j,j+1]×[k,k+1]·`pitch`; nodo = vértice entero.
* Marco 0 = placa del extremo **anclado** (z₀ hacia el interior del brazo); marco 7 = placa del extremo **libre** (z₇ hacia fuera).
* Puerto: z = −normal exterior (hacia la estructura). El marco de base de un puerto es el de herramienta girado 180° sobre x.
* Estado del robot: `(T_W0, q)`. Tras acoplar el extremo libre se llama `robot.swap_base(T_W0, q)`.

## Cómo cambiar el robot
Modifica `ArmParams` en `iw7/arm.py` (`dg`, `L1`, `L2`, `q_lim`, `masses`) o el paso de la red en `CubeLattice(pitch=...)`.
Vuelve a ejecutar las pruebas y `generar_figuras.py`: las figuras 6–10 muestran de inmediato qué nodos, pasos y esquinas
siguen siendo alcanzables.

## Lo que NO incluye (ver sección 17 del capítulo)
Contacto dinámico durante la captura del puerto (impacto), flexibilidad de los eslabones, fricción en las articulaciones,
colisión entre eslabones o con la carga, planificación global de la ruta de pies (búsqueda en grafos).

## Autoría y licencia

© 2026 **Alejandro Varela** · Redes: **@alejandro.varela.scifi**

Este código se distribuye bajo la **licencia MIT** (véase el archivo [`LICENSE`](../LICENSE) en la raíz del repositorio).
Forma parte del repositorio de código del libro *Robótica aplicada al espacio: modelos que se pueden ejecutar, verificar y romper*.
Todos los parámetros son didácticos (inventados); no es software de vuelo.
