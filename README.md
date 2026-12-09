# Robótica aplicada al espacio — Código del libro

Código en Python que acompaña al libro **«Robótica aplicada al espacio: modelos que se pueden ejecutar, verificar y romper»**
de **Alejandro Varela**.

Cada capítulo técnico toma un problema de robótica espacial de la misión ficticia **CANTERA-1**, lo reduce a un modelo
matemático mínimo y entrega un proyecto de Python/NumPy que reproduce las figuras y las cifras del texto.

> **Aviso.** Robots, misión y escenarios son diseños propios y didácticos. Las dimensiones, masas, empujes, límites,
> potencias y ruidos son valores inventados para ilustrar la teoría. No es software de vuelo, y los resultados se han
> verificado numéricamente (el código es coherente con el modelo), no con hardware ni con datos de misiones reales.

## Contenido

| Cap. | Carpeta | Tema | Pruebas |
|---|---|---|---|
| 1 | — | La misión CANTERA-1 (capítulo introductorio, sin código) | — |
| 2 | [`cap02_triped_minero_TM3`](cap02_triped_minero_TM3) | Trípode minero TM-3 con anclajes (paquete `rt3`) | 21 |
| 3 | [`cap03_trepador_RT4`](cap03_trepador_RT4) | Trepador de cuatro extremidades RT-4 (paquete `rt4`) | 11 |
| 4 | [`cap04_inchworm_IW7`](cap04_inchworm_IW7) | Ensamblador inchworm IW-7 (paquete `iw7`) | 24 |
| 5 | [`cap05_control_enjambres`](cap05_control_enjambres) | Control de enjambres (consenso, cobertura de Lloyd, subastas, transporte cooperativo; paquete `swarm`) | 14 |
| 6 | [`cap06_asignacion_dinamica_enjambre`](cap06_asignacion_dinamica_enjambre) | Asignación dinámica de tareas ante fallos (paquete `swarm`) | 19 |
| 7 | [`cap07_odometria_visual`](cap07_odometria_visual) | Odometría visual y estimación de pose (paquete `vo`) | 25 |
| 8 | [`cap08_captura_objetivo_rotacion`](cap08_captura_objetivo_rotacion) | Captura de objetivos en rotación (paquete `capture`) | 13 |

## Cómo usarlo

Cada capítulo es un proyecto independiente, con su propio `README.md` y `requirements.txt`.
Requiere Python 3.10 o superior.

```bash
cd cap02_triped_minero_TM3            # o el capítulo que quieras
python -m venv .venv && source .venv/bin/activate     # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                   # pruebas numéricas
python scripts/generar_figuras.py     # regenera las figuras en figuras/
```

Los comandos concretos de cada capítulo (ejemplos, métricas, Monte Carlo) están en su README y en el apéndice B del libro.
Los nombres de los paquetes conservan los de los proyectos originales, y los números de figura de los archivos pueden no
coincidir con los del libro (la correspondencia del capítulo 7 está en el apéndice B).

## Estructura de cada capítulo

```
capNN_nombre/
  <paquete>/       código del modelo
  scripts/         ejemplos, generación de figuras, métricas
  tests/           pruebas numéricas (pytest)
  figuras/         figuras generadas (PNG, 200 dpi) y resultados en JSON
  requirements.txt
  README.md
```

## Autoría y licencia

© 2026 **Alejandro Varela** · Redes: **@alejandro.varela.scifi**

Distribuido bajo la **licencia MIT**; véase [`LICENSE`](LICENSE).
