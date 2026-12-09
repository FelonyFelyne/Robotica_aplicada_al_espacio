"""Contacto y criterios de captura."""
from __future__ import annotations
import numpy as np

__all__ = ["effective_mass", "contact_impulse", "required_thrust", "max_tumble_rate"]


def effective_mass(m_c: float, m_t: float) -> float:
    """Masa reducida de un choque de punto entre dos cuerpos libres (sin rotación)."""
    return m_c * m_t / (m_c + m_t)


def contact_impulse(m_c: float, m_t: float, v_rel: float) -> float:
    """Impulso [N s] del primer contacto con velocidad relativa v_rel (choque perfectamente plástico)."""
    return effective_mass(m_c, m_t) * v_rel


def required_thrust(mass: float, w: float, radius: float) -> float:
    """Empuje para sostener la trayectoria circular del cazador alrededor del eje de giro: F = m w² ρ."""
    return mass * w * w * radius


def max_tumble_rate(F_max: float, mass: float, radius: float) -> float:
    """Velocidad de giro máxima (rad/s) que se puede sincronizar con empuje F_max a distancia ρ del eje: sqrt(F/(m ρ))."""
    return float(np.sqrt(F_max / (mass * radius)))
