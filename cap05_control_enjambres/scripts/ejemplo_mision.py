"""Misión integrada con y sin avería de dos robots."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from swarm.mission import run_mission

for fc in (None, 5, 8, 12):
    o = run_mission(fail_cycle=fc)
    print(f"avería en el ciclo {fc}: despliegue {o['cA']} + tránsito {o['cC']} + perforación {o['cD']} = {o['total_cycles']} ciclos "
          f"({o['total_hours']:.2f} h), sitios perforados {o['sites_done']}/6, separación mínima {o['sep_min']:.2f} m, sitios bloqueados {o['blocked']}")
