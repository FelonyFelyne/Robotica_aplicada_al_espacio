"""swarm: control didáctico de un enjambre de robots RT-3 para minería en asteroides (diseño original para el libro).

graphs     : grafos de comunicación, Laplaciano, conectividad algebraica, topologías.
consensus  : consenso, formación, fallos de enlaces.
coverage   : cobertura de Lloyd (Voronoi) sobre una densidad de interés.
avoidance  : campo potencial con giro + filtro de seguridad.
allocation : asignación de tareas (Húngaro y subasta de Bertsekas).
transport  : transporte cooperativo (matriz de agarre, robots necesarios).
agent      : parámetros del RT-3 como agente (paso, ciclo, huella, alcance).
mission    : misión integrada despliegue -> asignación -> tránsito -> trabajo, con averías.
"""
