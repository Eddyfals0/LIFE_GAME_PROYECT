"""
Buffer de experiencia para los agentes.

Almacena transiciones (observación, acción, recompensa, cache)
y calcula returns con descuento temporal para REINFORCE.
Optimizado: no almacena log_probs (redundante con cache).
"""

from __future__ import annotations

import numpy as np

from config.settings import TRAIN


class ExperienceBuffer:
    """
    Almacena la trayectoria de un agente durante un episodio.

    Cada step se registra con `push()` y al final del episodio
    se calculan los returns con descuento usando `compute_returns()`.

    NOTA: La normalización de returns se eliminó de aquí para evitar
    doble normalización con el baseline del Trainer.
    """

    def __init__(self):
        self.rewards: list[float] = []
        self.actions: list[int] = []
        self.caches: list[dict] = []

    def push(
        self,
        action: int,
        reward: float,
        cache: dict,
    ) -> None:
        """Registra una transición."""
        self.actions.append(action)
        self.rewards.append(reward)
        self.caches.append(cache)

    def compute_returns(self, gamma: float = TRAIN.gamma) -> np.ndarray:
        """
        Calcula returns con descuento temporal.

        G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + ...

        NO se normalizan aquí — el Trainer aplica el baseline.

        Returns:
            Array de returns brutos, uno por step.
        """
        T = len(self.rewards)
        if T == 0:
            return np.array([])

        returns = np.zeros(T)
        G = 0.0
        for t in reversed(range(T)):
            G = self.rewards[t] + gamma * G
            returns[t] = G

        return returns

    def clear(self) -> None:
        """Limpia el buffer para el siguiente episodio."""
        self.rewards.clear()
        self.actions.clear()
        self.caches.clear()

    def __len__(self) -> int:
        return len(self.rewards)
