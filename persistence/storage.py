"""
Persistencia de datos: guardado y carga de cerebros y estadísticas.

Serializa redes neuronales y métricas de entrenamiento en archivos .npz
dentro del directorio data/.
"""

from __future__ import annotations

import numpy as np

from config.settings import BEST_BRAIN_FILE, STATS_FILE
from ai.brain import EnhancedBrain


class Storage:
    """
    Gestor de persistencia para el entrenamiento.

    Maneja la serialización/deserialización de los mejores cerebros
    y las estadísticas acumuladas del entrenamiento.

    Attributes:
        best_age: Mejor tiempo de vida registrado (ms).
        resets_count: Número total de mundos reiniciados.
        cumulative_time_ms: Tiempo acumulado de entrenamiento (ms).
    """

    def __init__(self):
        self.best_age: int = 0
        self.best_brain: EnhancedBrain | None = None
        self.resets_count: int = 0
        self.cumulative_time_ms: int = 0

    def load(self) -> None:
        """Carga estadísticas y mejor cerebro del disco."""
        self._load_stats()
        self._load_brain()

    def save(self, elapsed_ms: int = 0) -> None:
        """
        Guarda estadísticas y mejor cerebro al disco.

        Args:
            elapsed_ms: Tiempo transcurrido desde el último save.
        """
        self.cumulative_time_ms += elapsed_ms
        self._save_stats()
        if self.best_brain is not None:
            self._save_brain()

    def update_best(self, age: int, brain: EnhancedBrain) -> bool:
        """
        Actualiza el récord si se superó.

        Args:
            age: Edad alcanzada por el agente.
            brain: Cerebro del agente.

        Returns:
            True si se estableció un nuevo récord.
        """
        if age > self.best_age:
            self.best_age = age
            self.best_brain = brain.copy()
            self._save_brain()
            return True
        return False

    def increment_resets(self) -> None:
        """Incrementa el contador de mundos reiniciados."""
        self.resets_count += 1

    # ─── Privado ─────────────────────────────────────

    def _save_brain(self) -> None:
        if self.best_brain is None:
            return
        params = self.best_brain.get_params()
        np.savez(str(BEST_BRAIN_FILE), **params)

    def _load_brain(self) -> None:
        path = str(BEST_BRAIN_FILE)
        try:
            data = np.load(path)
            brain = EnhancedBrain()
            params = {key: data[key] for key in data.files}
            brain.set_params(params)
            self.best_brain = brain
            print(f"[Storage] Cerebro cargado: mejor récord = {self.best_age} ms")
        except (FileNotFoundError, KeyError, ValueError):
            print("[Storage] No se encontró cerebro previo. Iniciando desde cero.")
            self.best_brain = None

    def _save_stats(self) -> None:
        np.savez(
            str(STATS_FILE),
            resets_count=self.resets_count,
            cumulative_time_ms=self.cumulative_time_ms,
            best_age=self.best_age,
        )

    def _load_stats(self) -> None:
        try:
            data = np.load(str(STATS_FILE))
            self.resets_count = int(data.get("resets_count", 0))
            self.cumulative_time_ms = int(data.get("cumulative_time_ms", 0))
            self.best_age = int(data.get("best_age", 0))
        except (FileNotFoundError, KeyError):
            self.resets_count = 0
            self.cumulative_time_ms = 0
            self.best_age = 0
