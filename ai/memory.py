"""
Buffer de experiencia para los agentes.

Almacena transiciones (observación, acción, recompensa, log_prob, cache)
y calcula returns con descuento temporal para REINFORCE.
"""

from __future__ import annotations

import numpy as np

from config.settings import TRAIN


class ExperienceBuffer:
    """
    Almacena la trayectoria de un agente durante un episodio.

    Cada step se registra con `push()` y al final del episodio
    se calculan los returns con descuento usando `compute_returns()`.
    """

    def __init__(self):
        self.log_probs: list[float] = []
        self.rewards: list[float] = []
        self.actions: list[int] = []
        self.caches: list[dict] = []

    def push(
        self,
        action: int,
        log_prob: float,
        reward: float,
        cache: dict,
    ) -> None:
        """Registra una transición."""
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.caches.append(cache)

    def compute_returns(self, gamma: float = TRAIN.gamma) -> np.ndarray:
        """
        Calcula returns con descuento temporal.

        G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + ...

        Los returns se normalizan (media=0, std=1) para estabilizar
        el entrenamiento.

        Returns:
            Array de returns normalizados, uno por step.
        """
        T = len(self.rewards)
        if T == 0:
            return np.array([])

        returns = np.zeros(T)
        G = 0.0
        for t in reversed(range(T)):
            G = self.rewards[t] + gamma * G
            returns[t] = G

        # Normalizar
        std = returns.std()
        if std > 1e-8:
            returns = (returns - returns.mean()) / std

        return returns

    def clear(self) -> None:
        """Limpia el buffer para el siguiente episodio."""
        self.log_probs.clear()
        self.rewards.clear()
        self.actions.clear()
        self.caches.clear()

    def __len__(self) -> int:
        return len(self.rewards)
