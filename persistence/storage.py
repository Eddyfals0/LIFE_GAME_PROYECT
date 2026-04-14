"""
Persistencia de datos: guardado y carga del shared brain y estadísticas.

v3: Storage ahora trabaja con el shared_brain del Trainer directamente.
El cerebro se guarda continuamente conforme mejora.
"""

from __future__ import annotations

import numpy as np

from config.settings import BEST_BRAIN_FILE, STATS_FILE
from ai.brain import EnhancedBrain


class Storage:
    """
    Gestor de persistencia para el entrenamiento.

    Attributes:
        best_age: Mejor tiempo de vida registrado (ms).
        resets_count: Número total de mundos reiniciados.
        cumulative_time_ms: Tiempo acumulado de entrenamiento (ms).
    """

    def __init__(self):
        self.best_age: int = 0
        self.resets_count: int = 0
        self.cumulative_time_ms: int = 0

    def load(self) -> None:
        """Carga estadísticas del disco."""
        self._load_stats()

    def load_brain(self) -> EnhancedBrain | None:
        """
        Carga el cerebro guardado en disco.

        Returns:
            El cerebro cargado, o None si no existe.
        """
        path = str(BEST_BRAIN_FILE)
        try:
            data = np.load(path)
            brain = EnhancedBrain()
            params = {key: data[key] for key in data.files}
            # Validar dimensiones (evita crash si la config cambió)
            if "W1" in params and params["W1"].shape[0] != brain.W1.shape[0]:
                print(f"[Storage] Cerebro incompatible (input {params['W1'].shape[0]} vs {brain.W1.shape[0]}). Descartando.")
                return None
            brain.set_params(params)
            print(f"[Storage] Cerebro cargado: {self.best_age}ms récord")
            return brain
        except (FileNotFoundError, KeyError, ValueError):
            print("[Storage] No se encontró cerebro previo. Iniciando desde cero.")
            return None

    def save(self, brain: EnhancedBrain, elapsed_ms: int = 0) -> None:
        """Guarda estadísticas y cerebro al disco."""
        self.cumulative_time_ms += elapsed_ms
        self._save_stats()
        self._save_brain(brain)

    def save_brain(self, brain: EnhancedBrain) -> None:
        """Guarda solo el cerebro (para saves intermedios)."""
        self._save_brain(brain)

    def update_best_age(self, age: int) -> bool:
        """Actualiza el récord de edad. Retorna True si es nuevo récord."""
        if age > self.best_age:
            self.best_age = age
            return True
        return False

    def increment_resets(self) -> None:
        self.resets_count += 1

    # ─── Privado ─────────────────────────────────────

    def _save_brain(self, brain: EnhancedBrain) -> None:
        params = brain.get_params()
        np.savez(str(BEST_BRAIN_FILE), **params)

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
