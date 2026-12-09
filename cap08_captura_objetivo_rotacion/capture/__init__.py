"""capture: acercamiento y sincronización de un cazador con un objetivo no cooperativo en rotación (diseño didáctico original).

rotation   : hat/vee, exp/log de SO(3), ángulo entre rotaciones.
orbit      : Clohessy-Wiltshire, matriz de transición, transferencias de dos impulsos, propagación kepleriana no lineal.
target     : rotación libre (Euler), invariantes, solución axisimétrica, cinemática del punto de agarre en LVLH.
chaser     : referencia de traslación, control de traslación y de actitud (SO(3)), simulación de la aproximación final.
rendezvous : saltos en V-bar y presupuesto de Δv.
contact    : masa reducida, impulso de contacto, límite de giro sincronizable.
"""
