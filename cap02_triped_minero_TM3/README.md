# Capítulo 2 · TM-3 (RT-3) — Cinemática y dinámica de un trípode minero con anclajes

Proyecto Python/NumPy que acompaña al capítulo 2 del libro *Robótica aplicada al espacio* (trípode minero TM-3; el paquete conserva su nombre original `rt3`).
El **RT-3 es un diseño original y didáctico**: sus dimensiones, masas y límites articulares son
parámetros inventados para el libro, no corresponden a ningún robot real.

## Puesta en marcha en PyCharm
1. *File ▸ Open…* y elige la carpeta `cap02_triped_minero_TM3`.
2. *Settings ▸ Project ▸ Python Interpreter ▸ Add Interpreter ▸ Virtualenv* (Python 3.10+).
3. En la terminal de PyCharm: `pip install -r requirements.txt` (incluye SciPy, usado sólo por `optimize_grip`).
4. Clic derecho sobre la carpeta del proyecto ▸ *Mark Directory as ▸ Sources Root*.
5. Ejecuta `scripts/ejemplo_basico.py`, `scripts/ejemplo_perforacion.py`, `scripts/ejemplo_dinamica_agarre.py` y después `scripts/generar_figuras.py` (crea `figuras/*.png`).
6. Pruebas: clic derecho en `tests/test_rt3.py` ▸ *Run 'pytest in test_rt3'* (o `python tests/test_rt3.py`).
7. `python scripts/metricas.py` imprime las cifras que se citan en el capítulo.

## Estructura
| Archivo | Contenido |
|---|---|
| `rt3/transforms.py` | Rotaciones, SE(3), matriz DH, exp/log de SO(3), Euler ZYZ, error de pose, **ajuste rígido (Kabsch)** |
| `rt3/leg.py` | Pata 3R: tabla DH, FK en forma cerrada, Jacobiano 3x3, det J, manipulabilidad, **IK analítica (4 soluciones)**, cono de la garra, inercias de los eslabones |
| `rt3/contacts.py` | Anclajes (punto + normal), matriz de agarre, reparto de fuerzas, margen de adherencia, **reparto óptimo con adherencia (programa lineal, SciPy)** |
| `rt3/robot.py` | Cuerpo triangular + 3 patas, marcos de montaje, restricción de contacto, **cinemática directa de la cadena cerrada**, herramienta de perforación |
| `rt3/topology.py` | Grafo cinemático, fórmula de Grübler, **movilidad numérica por rango** |
| `rt3/gait.py` | Marcha por anclajes (una pata en vuelo), trayectoria de vuelo, paso máximo por búsqueda binaria |
| `rt3/ik_numeric.py` | **IK numérica DLS** con amortiguación adaptativa (Nakamura-Hanafusa) y aceptación de paso |
| `rt3/newton_euler.py` | **Newton-Euler** de patas (recursión adelante/atrás) y del cuerpo; ecuación de las **fuerzas de agarre** `G f = r` y pares articulares |
| `rt3/dynamics.py` | Base libre: matrices de momento, Jacobiano generalizado, **giro del cuerpo con dos anclajes** |
| `rt3/plotting.py` | Funciones de dibujo para las figuras |
| `scripts/` | `ejemplo_basico.py`, `ejemplo_perforacion.py`, `ejemplo_dinamica_agarre.py`, `generar_figuras.py`, `metricas.py` |
| `tests/` | 21 verificaciones numéricas (IK↔FK, Jacobiano, Kabsch, Grübler vs. rango, matriz de agarre, marcha, CdM, giro con dos anclajes, DLS, Newton-Euler: estática/gravedad/potencia/masa/contraste con momentos, fuerzas de agarre) |
| `figuras/` | Figuras del capítulo (`fig01_esquema_rt3.png` es el esquema de partida; el resto lo genera el código) |

## Convenciones (resumen)
* Mundo W: la superficie del asteroide (parche plano) es el plano `z_W = 0` y `+z_W` es la **normal exterior**
  (en el capítulo 3, con una pared, el sentido es el contrario).
* Cuerpo B en el centroide del triángulo; `z_B` = eje de guiñada de las tres patas; `x_B` apunta a la pata 1 (índice 0).
* DH **estándar**: `A_i = Rz(θ_i) Tz(d_i) Tx(a_i) Rx(α_i)`. Unidades: metros y radianes (la API trabaja en radianes).
* La garra es una **rótula pasiva** (modo `S`): fija la posición del pie y deja libre su orientación,
  que debe caer dentro del cono de aceptación `LegParams.cone`. El modo `lock` (garra bloqueada) sólo se usa para verificar la teoría.

## Cómo ampliar (ideas para capítulos siguientes)
* Cambiar parámetros: `LegParams(a0=..., d1=..., L1=..., L2=..., cone=...)` y `BodyParams(side=..., mass=...)`.
* Superficies curvas: sustituir `nominal_anchors` por anclajes con normales variables (ya soportado por `Anchor.n`).
* Dinámica: inercias reales de eslabón, rotores y fricción; control de fuerzas internas con `internal_basis`; base flotante completa.
* Planificación: elegir anclajes sobre una nube de puntos con búsqueda en grafos usando `max_step` y `stance_ik` como prueba de alcanzabilidad.

## Autoría y licencia

© 2026 **Alejandro Varela** · Redes: **@alejandro.varela.scifi**

Este código se distribuye bajo la **licencia MIT** (véase el archivo [`LICENSE`](../LICENSE) en la raíz del repositorio).
Forma parte del repositorio de código del libro *Robótica aplicada al espacio: modelos que se pueden ejecutar, verificar y romper*.
Todos los parámetros son didácticos (inventados); no es software de vuelo.
