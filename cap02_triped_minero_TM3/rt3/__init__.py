"""RT-3: robot trepador didáctico de tres patas para microgravedad (diseño original para el libro).

Módulos
-------
transforms : rotaciones, transformaciones homogéneas, Denavit-Hartenberg, ajuste rígido (Kabsch).
leg        : pata 3R (cinemática directa, Jacobiano 3x3, cinemática inversa analítica, cono de garra).
contacts   : anclajes, matriz de agarre, reparto de fuerzas (mínima norma y óptimo con adherencia).
ik_numeric : cinemática inversa numérica DLS.
newton_euler : dinámica de Newton-Euler de patas y cuerpo, ecuación de fuerzas de agarre.
robot      : cuerpo triangular + 3 patas, restricciones de contacto (cadena cerrada), herramienta.
topology   : grafo cinemático, Grübler y movilidad numérica.
gait       : marcha por anclajes (una pata en vuelo a la vez).
dynamics   : base libre (microgravedad): momentos, Jacobiano generalizado, giro con dos anclajes.
plotting   : figuras para el libro (Matplotlib).
"""
from .transforms import *            # noqa: F401,F403
from .leg import Leg, LegParams      # noqa: F401
from .contacts import Anchor         # noqa: F401
from .robot import RobotRT3, BodyParams  # noqa: F401
