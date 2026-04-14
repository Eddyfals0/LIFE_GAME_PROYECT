"""
Entrenador REINFORCE con cerebro compartido (shared learning).

FIX CRÍTICO: En vez de entrenar el cerebro individual de cada agente
(que se descarta al morir), TODOS los agentes entrenan el MISMO cerebro
global. Esto multiplica ×500 la velocidad de aprendizaje.

Flujo:
  1. Agente vive, recolecta experiencia en su buffer
  2. Agente muere → su experiencia se re-forwarda por el shared_brain
  3. Gradientes se aplican al shared_brain
  4. Nuevos agentes nacen con copia del shared_brain (+ mutación)
"""

from __future__ import annotations

import numpy as np

from config.settings import TRAIN, BRAIN
from ai.brain import EnhancedBrain
from ai.memory import ExperienceBuffer


class Trainer:
    """
    Coordina el entrenamiento REINFORCE con un cerebro compartido.

    ANTES: Cada agente entrenaba su propio cerebro → 99.9% desperdiciado.
    AHORA: Todos los agentes contribuyen al mismo shared_brain.

    Attributes:
        shared_brain: El cerebro global que TODOS los agentes entrenan.
        baseline: Valor baseline actual (promedio de rewards).
        total_updates: Número de actualizaciones realizadas.
        best_age: Mejor tiempo de vida registrado.
    """

    def __init__(self, shared_brain: EnhancedBrain | None = None, cfg: object = TRAIN):
        self._cfg = cfg
        self.shared_brain = shared_brain or EnhancedBrain()
        self.baseline: float = 0.0
        self.total_updates: int = 0
        self.best_age: int = 0

    def compute_reward(
        self,
        alive: bool,
        ate: bool,
        drank: bool,
        died: bool,
        action: int = 0,
        hunger: float = 100.0,
        thirst: float = 100.0,
        dist_to_bush: float | None = None,
        dist_to_lake: float | None = None,
    ) -> float:
        """
        Calcula la recompensa inmediata para un step.

        Rebalanceado: proximity reward domina sobre alive reward,
        penalización por quedarse quieto.
        """
        if died:
            return self._cfg.reward_death

        reward = self._cfg.reward_alive

        if ate:
            reward += self._cfg.reward_eat
        if drank:
            reward += self._cfg.reward_drink

        # Penalizar quedarse quieto (acción 0)
        if action == 0:
            reward += self._cfg.reward_idle

        # Proximity reward: señal fuerte que guía hacia recursos
        radius = self._cfg.proximity_radius
        max_prox = self._cfg.reward_proximity

        if hunger < 60 and dist_to_bush is not None:
            proximity = max(0.0, 1.0 - dist_to_bush / radius)
            reward += max_prox * proximity

        if thirst < 60 and dist_to_lake is not None:
            proximity = max(0.0, 1.0 - dist_to_lake / radius)
            reward += max_prox * proximity

        # Penalización gradual por stats críticos
        if hunger < 30:
            reward += self._cfg.reward_low_stat
        if thirst < 30:
            reward += self._cfg.reward_low_stat

        return reward

    def train_from_buffer(self, buffer: ExperienceBuffer) -> float:
        """
        Entrena el SHARED BRAIN usando la experiencia de cualquier agente.

        DIFERENCIA CLAVE: Re-forwarda las observaciones a través del
        shared_brain para obtener gradientes correctos, y aplica los
        updates al shared_brain (no al cerebro del agente muerto).

        Args:
            buffer: Buffer de experiencia del agente muerto.

        Returns:
            Return promedio del episodio (para logging).
        """
        if len(buffer) == 0:
            return 0.0

        returns = buffer.compute_returns(gamma=self._cfg.gamma)

        # Actualizar baseline
        avg_return = float(returns.mean()) if len(returns) > 0 else 0.0
        self.baseline = (
            (1 - self._cfg.baseline_alpha) * self.baseline
            + self._cfg.baseline_alpha * avg_return
        )

        # Restar baseline y normalizar
        adjusted_returns = returns - self.baseline
        std = adjusted_returns.std()
        if std > 1e-8:
            adjusted_returns = adjusted_returns / std

        # Re-forward observaciones por el SHARED brain para caches correctos
        new_caches = []
        for cache in buffer.caches:
            obs = cache["x"]
            _, new_cache = self.shared_brain.forward(obs)
            new_caches.append(new_cache)

        # Aplicar gradiente al SHARED brain
        self.shared_brain.policy_gradient_update(
            saved_caches=new_caches,
            saved_actions=buffer.actions,
            returns=adjusted_returns,
        )

        self.total_updates += 1
        buffer.clear()

        return avg_return
