"""Del RT-3 al agente del enjambre: parámetros de movimiento deducidos del ciclo de marcha del capítulo 3.

Un RT-3 avanza por ciclos: tres vuelos de pata (3 s cada uno) y el avance del cuerpo (6 s) con un paso de 0,30 m
(el paso máximo calculado en el capítulo 3 es de unos 0,48 m hacia adelante). Cada ciclo dura, por tanto, 15 s y la
velocidad media es de 0,02 m/s. El enjambre se simula en tiempo discreto con UN PASO = UN CICLO.
Modos del agente:  'transito' (marcha), 'anclado' (reposo con 3 garras), 'trabajo' (perforando, anclado), 'fallo'.
"""
from __future__ import annotations
from dataclasses import dataclass

__all__ = ["AgentParams", "MODES"]

MODES = ("transito", "anclado", "trabajo", "fallo")


@dataclass
class AgentParams:
    step: float = 0.30            # paso por ciclo [m]  (capítulo 3: 0,30 m, máximo 0,48 m)
    t_flight: float = 3.0         # vuelo de una pata [s]
    t_advance: float = 6.0        # avance del cuerpo con tres anclajes [s]
    footprint: float = 1.2        # radio de la huella (anclajes a 1,0 m + garra) [m]
    comm_range: float = 12.0      # alcance de radio entre robots [m]
    work_cycles: int = 80         # ciclos de perforación por sitio (20 min)

    @property
    def cycle_time(self) -> float:
        return 3 * self.t_flight + self.t_advance

    @property
    def v_mean(self) -> float:
        return self.step / self.cycle_time

    @property
    def d_safe(self) -> float:
        return 2 * self.footprint + 0.1      # separación mínima entre centros (con 10 cm de holgura)
