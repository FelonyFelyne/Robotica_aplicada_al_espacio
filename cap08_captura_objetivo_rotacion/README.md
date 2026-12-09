# Capítulo 8 · Captura de un objetivo no cooperativo en rotación

Proyecto Python/NumPy que acompaña al capítulo 8 del libro *Robótica aplicada al espacio*.
Es un **diseño original y didáctico**: masas, inercias, empuje y tolerancias son parámetros inventados.
Modela un cazador de 1 000 kg que se acerca a un objetivo de 1 500 kg en rotación libre y sincroniza traslación y actitud con su punto de agarre.

## Puesta en marcha en PyCharm
1. *File ▸ Open…* y elige la carpeta `cap08_captura_objetivo_rotacion`.
2. *Settings ▸ Project ▸ Python Interpreter ▸ Add Interpreter ▸ Virtualenv* (Python 3.10+).
3. En la terminal de PyCharm: `pip install -r requirements.txt`.
4. Clic derecho sobre la carpeta del proyecto ▸ *Mark Directory as ▸ Sources Root*.
5. Ejecuta `scripts/ejemplo_acercamiento.py` y `scripts/ejemplo_captura.py`, y después `scripts/generar_figuras.py` (crea `figuras/*.png`, algo menos de un minuto).
6. Pruebas: clic derecho en `tests/test_capture.py` ▸ *Run 'pytest in test_capture'* (o `python tests/test_capture.py`).
7. `python scripts/metricas.py` imprime las cifras que se citan en el capítulo.

## Estructura
| Archivo | Contenido |
|---|---|
| `capture/rotation.py` | hat/vee, exp/log de SO(3), reortonormalización, ángulo entre rotaciones |
| `capture/orbit.py` | Clohessy-Wiltshire, matriz de transición, salto de dos impulsos, Kepler RK4, conversiones inercial ↔ LVLH |
| `capture/target.py` | Ecuaciones de Euler (RK4), invariantes, solución axisimétrica, cinemática del agarre en inercial y LVLH |
| `capture/chaser.py` | Referencia (V-bar, fusión, asentamiento, cierre), linealización exacta de CW con saturación, control geométrico de actitud en SO(3), simulación |
| `capture/rendezvous.py` | Saltos en V-bar, plan de largo alcance, error con la dinámica no lineal |
| `capture/contact.py` | Masa reducida, impulso del contacto, empuje y giro máximo sincronizable |
| `scripts/` | `ejemplo_acercamiento.py`, `ejemplo_captura.py`, `generar_figuras.py`, `metricas.py` |
| `tests/` | 13 verificaciones numéricas (CW vs. integración y vs. Kepler, invariantes de Euler, solución analítica, estabilidad, cinemática del agarre, captura, cota de giro, sesgo) |

## Convenciones
* LVLH: x radial (hacia afuera), y a lo largo de la trayectoria, z normal al plano orbital; gira con n alrededor de z.
* `R_IB`: cuerpo del objetivo → inercial. Cazador: eje x_C a lo largo de la garra (a `L_g` = 2,5 m del CdM).
* Paso de simulación: 0,25 s; la aproximación final dura 570 s (180 + 240 + 60 + 90).
* Criterios de captura (en `capture_metrics`): 5 cm, 3 cm/s, 3° y 0,5 °/s.

## Cómo ampliar
* Estimación del objetivo (visión + filtro de Kalman) en lugar de la actitud conocida; inercia desconocida.
* Brazo robótico con cinemática y reacción en la base (capítulos anteriores) y colisiones con la geometría real.
* Órbitas excéntricas, J₂ y resistencia atmosférica; fallos de propulsores.
* Dinámica del conjunto cazador-objetivo tras la captura y detumbling.

## Autoría y licencia

© 2026 **Alejandro Varela** · Redes: **@alejandro.varela.scifi**

Este código se distribuye bajo la **licencia MIT** (véase el archivo [`LICENSE`](../LICENSE) en la raíz del repositorio).
Forma parte del repositorio de código del libro *Robótica aplicada al espacio: modelos que se pueden ejecutar, verificar y romper*.
Todos los parámetros son didácticos (inventados); no es software de vuelo.
