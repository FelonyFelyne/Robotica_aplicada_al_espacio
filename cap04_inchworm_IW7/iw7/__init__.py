"""IW-7: robot didáctico tipo oruga geométrica (inchworm) de 7 GDL para ensamblar estructuras cúbicas.

Módulos
-------
transforms : rotaciones, SE(3), Denavit-Hartenberg, grupo de rotaciones del cubo (reutiliza el cap. del RT-4).
arm        : brazo simétrico 7R (FK, Jacobiano, IK analítica con ángulo de brazo, inversión de cadena).
lattice    : red cúbica, nodos, puertos de agarre, poses de acoplamiento, colisiones, masa e inercia.
robot      : brazo + red: agarre doble (cadena cerrada), alternancia del agarre, holgura.
gait       : marcha por agarres alternos (arco de vuelo, IK continua, pasos planos y de esquina).
assembly   : recoger y colocar cubos (24 orientaciones de agarre), mapa de celdas alcanzables.
dynamics   : estructura flotante en microgravedad: momentos y reacción de la estructura.
ik_numeric : IK numérica DLS (fija, adaptativa), reinicios, comparación con la analítica.
newton_euler: dinámica de eslabones (Newton-Euler recursivo), M(q), h(q,qd), trayectorias y cargas en el anclaje.
grasp      : precarga mínima de pinza y de anclaje (4 almohadillas con fricción de Coulomb).
schematic  : esquema cinemático simplificado (fondo oscuro) para el libro.
plotting   : figuras para el libro (Matplotlib).
"""
from .transforms import *            # noqa: F401,F403
from .arm import Arm, ArmParams       # noqa: F401
from .lattice import CubeLattice, Port  # noqa: F401
from .robot import IW7                # noqa: F401
