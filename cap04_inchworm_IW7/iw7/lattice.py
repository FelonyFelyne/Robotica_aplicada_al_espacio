"""Red cúbica: celdas, nodos, puertos de agarre, poses de acoplamiento y colisiones.

* Una CELDA (i, j, k) es un cubo de arista `pitch` que ocupa [i, i+1] x [j, j+1] x [k, k+1] (en unidades de pitch).
* Un NODO es un vértice de la red: coordenadas enteras (i, j, k). Su posición es nodo * pitch.
* Un PUERTO es un nodo + la normal exterior de una cara expuesta que lo contiene. Un nodo en una arista
  o esquina de la estructura tiene 2 o 3 puertos (uno por cada cara expuesta).
* Pose del puerto (marco de herramienta acoplada): origen en el nodo, z = -normal (apunta HACIA la
  estructura), x = tangente canónica; el acoplamiento admite 4 giros de 90° (k = 0..3).
* Pose de base del puerto (extremo anclado): la misma, girada 180° sobre x, de modo que z0 = +normal
  apunta hacia el espacio libre, que es donde se despliega el brazo.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .transforms import hom, rot_z, rot_x

DIRS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
FLIP = hom(rot_x(np.pi))


@dataclass(frozen=True)
class Port:
    node: tuple          # (i, j, k) enteros
    normal: tuple        # normal exterior de la cara expuesta (vector unitario con un solo componente no nulo)


class CubeLattice:
    def __init__(self, cells, pitch: float = 0.5, cube_mass: float = 2.0):
        self.cells = set(tuple(int(v) for v in c) for c in cells)
        self.pitch = float(pitch)
        self.cube_mass = float(cube_mass)

    # ------------------------------------------------------------------ construcción
    @classmethod
    def box(cls, nx, ny, nz, pitch=0.5, origin=(0, 0, 0), cube_mass=2.0):
        cells = [(origin[0] + i, origin[1] + j, origin[2] + k)
                 for i in range(nx) for j in range(ny) for k in range(nz)]
        return cls(cells, pitch, cube_mass)

    def copy(self):
        return CubeLattice(self.cells, self.pitch, self.cube_mass)

    def add_cell(self, c):
        self.cells.add(tuple(int(v) for v in c))

    def has(self, c) -> bool:
        return tuple(c) in self.cells

    # ------------------------------------------------------------------ geometría
    def node_pos(self, node) -> np.ndarray:
        return np.asarray(node, float) * self.pitch

    def cell_center(self, c) -> np.ndarray:
        return (np.asarray(c, float) + 0.5) * self.pitch

    def ports(self):
        """Todos los puertos: por cada cara expuesta de cada celda, sus 4 vértices."""
        out = set()
        for c in self.cells:
            for n in DIRS:
                nb = (c[0] + n[0], c[1] + n[1], c[2] + n[2])
                if nb in self.cells:
                    continue
                a = int(np.argmax(np.abs(n)))
                b, d = [i for i in range(3) if i != a]
                for ob in (0, 1):
                    for od in (0, 1):
                        node = [0, 0, 0]
                        node[a] = c[a] + (1 if n[a] > 0 else 0)
                        node[b] = c[b] + ob
                        node[d] = c[d] + od
                        out.add(Port(tuple(node), tuple(n)))
        return sorted(out, key=lambda p: (p.node, p.normal))

    def frontier_cells(self):
        """Celdas libres que comparten una cara con la estructura (sitios donde se puede colocar un cubo)."""
        out = set()
        for c in self.cells:
            for n in DIRS:
                nb = (c[0] + n[0], c[1] + n[1], c[2] + n[2])
                if nb not in self.cells:
                    out.add(nb)
        return sorted(out)

    # ------------------------------------------------------------------ poses de acoplamiento
    def port_pose(self, port: Port, k: int = 0) -> np.ndarray:
        """Pose (4x4, mundo) de la herramienta acoplada al puerto con giro k*90° alrededor de su eje."""
        n = np.array(port.normal, float)
        a = int(np.argmax(np.abs(n)))
        zp = -n
        xp = np.zeros(3)
        xp[(a + 1) % 3] = 1.0
        yp = np.cross(zp, xp)
        R = np.column_stack([xp, yp, zp]) @ rot_z(k * np.pi / 2)
        return hom(R, self.node_pos(port.node))

    def base_pose(self, port: Port, k: int = 0) -> np.ndarray:
        """Pose (4x4, mundo) del marco 0 del brazo cuando su extremo base está acoplado al puerto."""
        return self.port_pose(port, k) @ FLIP

    # ------------------------------------------------------------------ colisiones
    def clearance(self, pts, exclude=()) -> float:
        """Distancia mínima de un conjunto de puntos (M x 3) a la unión de cubos (0 si está dentro)."""
        cells = [c for c in self.cells if c not in set(exclude)]
        if not cells:
            return np.inf
        lo = np.array(cells, float) * self.pitch
        hi = lo + self.pitch
        P = np.asarray(pts, float)[:, None, :]
        d = np.maximum(np.maximum(lo[None] - P, P - hi[None]), 0.0)
        return float(np.min(np.linalg.norm(d, axis=2)))

    # ------------------------------------------------------------------ masa e inercia (cubo macizo equivalente)
    def mass(self) -> float:
        return self.cube_mass * len(self.cells)

    def center_of_mass(self) -> np.ndarray:
        return np.mean([self.cell_center(c) for c in self.cells], axis=0)

    def inertia(self) -> np.ndarray:
        """Tensor de inercia respecto del CdM. Cada cubo se aproxima como un sólido de lado `pitch`."""
        m, l = self.cube_mass, self.pitch
        com = self.center_of_mass()
        I = np.zeros((3, 3))
        for c in self.cells:
            r = self.cell_center(c) - com
            I += m * (l * l / 6.0) * np.eye(3) + m * (r @ r * np.eye(3) - np.outer(r, r))
        return I
