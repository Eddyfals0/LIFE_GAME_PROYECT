"""
Gestión de recursos del entorno: arbustos (comida) y lagos (agua).

Los recursos se representan como conjuntos de coordenadas (x, y) para
búsquedas O(1). Los arbustos se regeneran tras un tiempo configurable.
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
