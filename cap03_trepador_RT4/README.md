# Capítulo 3 · RT-4 — Modelo cinemático de un robot trepador de cuatro extremidades

Proyecto Python/NumPy que acompaña al capítulo 3 del libro *Robótica aplicada al espacio*.
El **RT-4 es un diseño original y didáctico**: sus dimensiones, masas y límites articulares son
parámetros inventados para el libro, no corresponden a ningún robot comercial.

## Puesta en marcha en PyCharm
1. *File ▸ Open…* y elige la carpeta `cap03_trepador_RT4`.
2. *Settings ▸ Project ▸ Python Interpreter ▸ Add Interpreter ▸ Virtualenv* (Python 3.10+).
3. En la terminal de PyCharm: `pip install -r requirements.txt`.
4. Clic derecho sobre la carpeta del proyecto ▸ *Mark Directory as ▸ Sources Root*.
5. Ejecuta `scripts/ejemplo_basico.py` y después `scripts/generar_figuras.py` (crea `figuras/*.png`).
6. Pruebas: clic derecho en `tests/test_rt4.py` ▸ *Run 'pytest in test_rt4'* (o `python tests/test_rt4.py`).

## Estructura
| Archivo | Contenido |
|---|---|
| `rt4/transforms.py` | Rotaciones, SE(3), matriz DH, exp/log de SO(3), Euler ZYZ, error de pose |
| `rt4/limb.py` | Extremidad 6R: tabla DH, FK, Jacobiano geométrico, manipulabilidad, **IK analítica (8 soluciones)** |
| `rt4/robot.py` | Cuerpo + 4 patas, marcos de montaje, restricción de contacto (cadena cerrada), polígono de apoyo |
| `rt4/gait.py` | Marcha por apoyos (una pata en vuelo), trayectoria de vuelo en arco |
| `rt4/dynamics.py` | Base libre (microgravedad): matrices de momento, Jacobiano generalizado, reacción del cuerpo |
| `rt4/ik_numeric.py` | IK numérica por mínimos cuadrados amortiguados (DLS fijo/adaptativo) y velocidades articulares amortiguadas |
| `rt4/limb_dynamics.py` | **Newton-Euler recursivo** de una pata con inercias reales: pares, matriz de masa, dinámica directa, energía |
| `rt4/grasp.py` | Equilibrio y **reparto de fuerzas de agarre** (mínima norma / mínimo par) con comprobación independiente del cuerpo |
| `rt4/plotting.py` | Funciones de dibujo para las figuras |
| `scripts/` | `ejemplo_basico.py`, `ejemplo_dinamica.py`, `generar_figuras.py` (12 figuras + `figuras/resultados_numericos.json`) |
| `tests/` | Verificaciones numéricas (IK↔FK, DLS, Jacobiano vs. diferencias finitas, cierre de cadena, marcha continua, conservación del CdM, gravedad vs. gradiente de energía, balance de potencia, equilibrio del cuerpo) |

## Convenciones (resumen)
* Mundo W: la pared es el plano `z_W = 0`; `+z_W` apunta **hacia** la pared. Cuerpo B alineado con W.
* DH **estándar**: `A_i = Rz(θ_i) Tz(d_i) Tx(a_i) Rx(α_i)`. Unidades: metros y radianes (la API trabaja en radianes).
* La herramienta se acopla al anclaje con su eje `z` apuntando a la pared.

## Notas importantes
* **Marcha:** `crawl_cycle` marca un cuadro como válido solo si la IK es alcanzable **y continua** (salto articular ≤ `umbral_salto`). Con la geometría por defecto el paso máximo continuo es ≈ 0,19 m; con 0,20 m la IK solo existe cambiando de rama.
* **Dinámica:** `limb_dynamics.py` usa inercias reales; `dynamics.py` (base libre) aún usa masas puntuales. Unificarlos es una buena extensión.
* **Reparto de agarre:** casi estático, sin conos de fricción; los límites de contacto y de motor (`ContactLimits`) son didácticos.
* **Tiempos de cómputo** de la IK dependen del equipo; los de la figura 9 son orientativos.

## Cómo ampliar (ideas para capítulos siguientes)
* Cambiar parámetros: `LimbParams(...)`, `BodyParams(...)` y los eslabones de `default_links(...)`.
* Reparto de agarre con conos de fricción linealizados (QP) y fuerzas unilaterales.
* Unificar `dynamics.py` con las inercias de `limb_dynamics.py` (base libre con Newton-Euler completo).
* Planificación de anclajes sobre una estructura (búsqueda en grafos) y control (par calculado, control de impedancia).

## Autoría y licencia

© 2026 **Alejandro Varela** · Redes: **@alejandro.varela.scifi**

Este código se distribuye bajo la **licencia MIT** (véase el archivo [`LICENSE`](../LICENSE) en la raíz del repositorio).
Forma parte del repositorio de código del libro *Robótica aplicada al espacio: modelos que se pueden ejecutar, verificar y romper*.
Todos los parámetros son didácticos (inventados); no es software de vuelo.
