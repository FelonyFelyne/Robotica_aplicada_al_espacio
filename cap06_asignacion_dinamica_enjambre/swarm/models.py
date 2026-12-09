"""Modelos de datos: robots, tareas, cargadores, parámetros y fallos."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

CAPS = ("mobility", "radio", "camera", "spectro", "drill")      # capacidades que pueden fallar


@dataclass
class Params:
    """Parámetros didácticos (inventados) del enjambre. Unidades: m, s, W, Wh."""
    v: float = 0.5               # velocidad de avance [m/s]
    p_move: float = 60.0         # potencia de locomoción [W]
    p_base: float = 12.0         # consumo base (computador, térmico) [W]
    p_relay: float = 8.0         # potencia extra de transmisión al sostener un relevo [W]
    E_max: float = 160.0         # capacidad nominal de la batería [Wh]
    reserve: float = 0.08        # reserva mínima, fracción de E_max
    charge_target: float = 0.85  # carga objetivo, fracción de E_max
    comm_range: float = 140.0    # alcance de radio robot-robot y robot-base [m]
    eta_transfer: float = 0.8    # rendimiento de la transferencia de energía robot a robot
    tau: float = 3 * 3600.0      # constante del descuento temporal del valor [s]
    lam_E: float = 0.05          # penalización de energía [puntos/Wh]
    dt: float = 30.0             # paso de simulación [s]
    detect_sensor: float = 30.0  # retraso de detección de fallo autodiagnosticado [s]
    detect_radio: float = 120.0  # retraso de detección de fallo de radio (silencio) [s]
    replan_period: float = 600.0 # replanificación periódica [s]
    incumbency: float = 0.08     # bonificación de histéresis para quien ya tiene la tarea (fracción)
    link_penalty: float = 0.4    # fracción del valor de una muestra si no hay enlace al completarse
    relay_horizon: float = 1800.0  # horizonte de valoración de un relevo [s]


@dataclass
class Task:
    id: str
    kind: str                    # 'sample' | 'relay' | 'rescue'
    pos: tuple
    caps: frozenset = frozenset(("mobility",))
    dur: float = 0.0             # duración del trabajo [s] (relevo: indefinida)
    power: float = 0.0           # potencia extra durante el trabajo [W]
    value: float = 0.0           # puntos (muestreo, rescate) o puntos/s (relevo)
    t_close: float = float("inf")  # plazo: terminada después, la muestra no vale nada [s]
    link_required: bool = False  # el valor completo exige enlace con la base al terminar
    post: int = -1               # índice del puesto de relevo
    target: int = -1             # rescate: id del robot varado
    amount: float = 0.0          # rescate: energía a transferir [Wh]
    done: bool = False


@dataclass
class Charger:
    pos: tuple
    slots: int = 3
    power: float = 250.0         # [W] por plaza


@dataclass
class Fault:
    t: float
    robot: int
    kind: str                    # 'drill' | 'spectro' | 'camera' | 'radio' | 'fade' | 'leak'
    param: float = 0.0           # fade: factor de capacidad residual; leak: potencia extra [W]


@dataclass
class Robot:
    id: int
    x: float
    y: float
    E: float
    E_max: float
    caps: set = field(default_factory=lambda: set(CAPS))        # capacidades reales
    known: set = field(default_factory=lambda: set(CAPS))       # capacidades que conoce el enjambre
    known_E_max: float = 0.0
    leak: float = 0.0
    alive: bool = True
    state: str = "idle"          # idle|move|work|queue|charge|hold|stranded|dead
    route: list = field(default_factory=list)
    cur: object = None           # tarea en curso o ('charge', k)
    work_left: float = 0.0
    leg: list = field(default_factory=list)
    leg_i: int = 0
    known_fault: bool = False
    leg_target: object = None
    leg_scale: float = 1.0
    release_pending: bool = False
    route_hold: bool = False

    @property
    def pos(self):
        return (self.x, self.y)


def snapshot_view(r: Robot):
    """Vista que usan los planificadores: capacidades *conocidas* y energía actual."""
    return dict(id=r.id, x=r.x, y=r.y, E=r.E, E_max=r.known_E_max or r.E_max, caps=set(r.known), leak=r.leak)
