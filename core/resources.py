"""
Gestión de recursos del entorno: arbustos (comida) y lagos (agua).

Los recursos se representan como conjuntos de coordenadas (x, y) para
búsquedas O(1). Los arbustos se regeneran tras un tiempo configurable.
Incluye búsqueda de recurso más cercano para proximity reward.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

from config.settings import MAP

if TYPE_CHECKING:
    pass


class ResourceManager:
    """
    Administra los recursos de un mundo individual.

    Attributes:
        bushes: Conjunto de posiciones (x, y) con arbustos activos.
        lakes: Conjunto de posiciones (x, y) con lagos (permanentes).
        _regen_queue: Lista de (posición, tiempo_de_regeneración).
    """

    def __init__(self, map_cfg: object = MAP):
        self._cfg = map_cfg
        self.bushes: set[tuple[int, int]] = set()
        self.lakes: set[tuple[int, int]] = set()
        self._regen_queue: list[tuple[tuple[int, int], int]] = []

    def generate(self) -> None:
        """Genera recursos aleatorios en el mapa."""
        self.bushes = {
            (random.randrange(self._cfg.width), random.randrange(self._cfg.height))
            for _ in range(self._cfg.bush_count)
        }
        self.lakes = {
            (random.randrange(self._cfg.width), random.randrange(self._cfg.height))
            for _ in range(self._cfg.lake_count)
        }
        self._regen_queue.clear()

    def consume_bush(self, x: int, y: int, current_time_ms: int) -> bool:
        """
        Consume un arbusto en (x, y). Retorna True si había uno.

        El arbusto se programa para regenerarse tras bush_regen_time_ms.
        """
        pos = (x, y)
        if pos in self.bushes:
            self.bushes.remove(pos)
            regen_at = current_time_ms + self._cfg.bush_regen_time_ms
            self._regen_queue.append((pos, regen_at))
            return True
        return False

    def has_bush(self, x: int, y: int) -> bool:
        """Verifica si hay un arbusto en (x, y)."""
        return (x, y) in self.bushes

    def has_lake(self, x: int, y: int) -> bool:
        """Verifica si hay un lago en (x, y)."""
        return (x, y) in self.lakes

    def update(self, current_time_ms: int) -> None:
        """Regenera arbustos cuyo tiempo de espera ha expirado."""
        still_waiting = []
        for pos, regen_at in self._regen_queue:
            if current_time_ms >= regen_at:
                self.bushes.add(pos)
            else:
                still_waiting.append((pos, regen_at))
        self._regen_queue = still_waiting

    def cell_content(self, x: int, y: int) -> int:
        """
        Retorna el tipo de contenido en la celda (x, y).

        Returns:
            0 = vacío, 1 = arbusto, 2 = lago
        """
        if self.has_bush(x, y):
            return 1
        if self.has_lake(x, y):
            return 2
        return 0

    def nearest_bush_distance(self, x: int, y: int, max_radius: int = 10) -> float | None:
        """
        Calcula la distancia Manhattan al arbusto más cercano.

        Búsqueda limitada a max_radius para eficiencia.

        Returns:
            Distancia Manhattan, o None si no hay arbusto dentro del radio.
        """
        return self._nearest_distance(x, y, self.bushes, max_radius)

    def nearest_lake_distance(self, x: int, y: int, max_radius: int = 10) -> float | None:
        """
        Calcula la distancia Manhattan al lago más cercano.

        Returns:
            Distancia Manhattan, o None si no hay lago dentro del radio.
        """
        return self._nearest_distance(x, y, self.lakes, max_radius)

    @staticmethod
    def _nearest_distance(
        x: int, y: int, resource_set: set[tuple[int, int]], max_radius: int
    ) -> float | None:
        """Búsqueda de distancia mínima Manhattan dentro de un radio."""
        best = None
        for rx, ry in resource_set:
            dist = abs(rx - x) + abs(ry - y)
            if dist <= max_radius:
                if best is None or dist < best:
                    best = dist
                    if dist == 0:
                        return 0.0  # Early exit
        return float(best) if best is not None else None
