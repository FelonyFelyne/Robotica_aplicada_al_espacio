"""RT-4: robot trepador didáctico de cuatro extremidades (diseño original para el libro).

Módulos
-------
transforms : rotaciones, transformaciones homogéneas, Denavit-Hartenberg.
limb       : extremidad 6R (cinemática directa, Jacobiano, cinemática inversa analítica).
robot      : cuerpo + 4 extremidades, restricciones de contacto (cadena cerrada).
gait       : generación de marcha por apoyos (una pata a la vez).
ik_numeric : IK numérica por mínimos cuadrados amortiguados (DLS).
limb_dynamics : Newton-Euler recursivo con inercias reales (pata).
grasp      : equilibrio y reparto de fuerzas de agarre en los anclajes.
dynamics   : base libre (microgravedad): momentos, Jacobiano generalizado.
plotting   : figuras para el libro (Matplotlib).
"""
from .transforms import *          # noqa: F401,F403
from .limb import Limb, LimbParams  # noqa: F401
from .robot import RobotRT4, BodyParams  # noqa: F401
from .ik_numeric import ik_dls, velocidad_articular, IKResult  # noqa: F401,E402
from .limb_dynamics import LimbDynamics, LinkInertia  # noqa: F401,E402
from .grasp import distribute_forces, ContactLimits, body_balance_residual  # noqa: F401,E402
