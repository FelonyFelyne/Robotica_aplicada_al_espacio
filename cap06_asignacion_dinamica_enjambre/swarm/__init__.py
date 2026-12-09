"""swarm: asignación dinámica de tareas en un enjambre de robots espaciales ante fallos de sensor y batería."""
from .models import Params, Task, Charger, Fault, Robot, CAPS
from .world import World
from .scenario import make_scenario, random_faults
from .sim import Sim, Result
from .policies import make_policy
