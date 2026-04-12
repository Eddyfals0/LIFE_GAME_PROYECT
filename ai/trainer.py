"""
Entrenador REINFORCE con baseline adaptativo.

Gestiona el ciclo de entrenamiento: recolecta experiencias
de todos los agentes, calcula returns, y actualiza las redes.
"""

from __future__ import annotations

import numpy as np

from config.settings import TRAIN
from ai.brain import EnhancedBrain
from ai.memory import ExperienceBuffer


class Trainer:
    """
    Coordina el entrenamiento REINFORCE sobre múltiples agentes.

    Mantiene un baseline adaptativo (promedio móvil exponencial
    de los returns) para reducir la varianza del gradiente.

    Attributes:
        baseline: Valor baseline actual (promedio de rewards).
        total_updates: Número de actualizaciones realizadas.
    """

    def __init__(self, cfg: object = TRAIN):
        self._cfg = cfg
        self.baseline: float = 0.0
        self.total_updates: int = 0

    def compute_reward(
        self,
        alive: bool,
        ate: bool,
        drank: bool,
        died: bool,
    ) -> float:
        """
        Calcula la recompensa inmediata para un step.

        Args:
            alive: Si el agente sigue vivo tras este step.
            ate: Si el agente comió un arbusto.
            drank: Si el agente bebió de un lago.
            died: Si el agente murió en este step.

        Returns:
            Recompensa escalar.
        """
        if died:
            return self._cfg.reward_death

        reward = self._cfg.reward_alive
        if ate:
            reward += self._cfg.reward_eat
        if drank:
            reward += self._cfg.reward_drink
        return reward

    def update_agent(self, brain: EnhancedBrain, buffer: ExperienceBuffer) -> float:
        """
        Actualiza la red neuronal de un agente con su experiencia acumulada.

        Args:
            brain: Red neuronal del agente.
            buffer: Buffer de experiencia del episodio.

        Returns:
            Return promedio del episodio (para logging).
        """
        if len(buffer) == 0:
            return 0.0

        returns = buffer.compute_returns(gamma=self._cfg.gamma)

        # Actualizar baseline (media móvil exponencial)
        avg_return = float(returns.mean()) if len(returns) > 0 else 0.0
        self.baseline = (
            (1 - self._cfg.baseline_alpha) * self.baseline
            + self._cfg.baseline_alpha * avg_return
        )

        # Restar baseline para reducir varianza
        adjusted_returns = returns - self.baseline

        # Actualizar pesos via policy gradient
        brain.policy_gradient_update(
            saved_log_probs=buffer.log_probs,
            saved_caches=buffer.caches,
            saved_actions=buffer.actions,
            returns=adjusted_returns,
        )

        self.total_updates += 1
        buffer.clear()

        return avg_return
