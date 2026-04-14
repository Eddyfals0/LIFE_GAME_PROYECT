"""
Mundo simulado individual.

Cada mundo contiene sus propios recursos y agentes.
Los agentes entrenan el SHARED BRAIN del Trainer al morir.

v3: Integración con shared learning. Agentes reciben copia del
shared_brain al nacer/reset.
"""

from __future__ import annotations

import random
from typing import Callable

from config.settings import MAP, AGENT, TRAIN
from core.resources import ResourceManager
from core.agent import Agent
from ai.brain import EnhancedBrain
from ai.trainer import Trainer


class World:
    """
    Instancia individual de un mundo de simulación.

    CAMBIO v3: Los agentes se crean con el shared_brain del trainer.
    El world ya no gestiona "mejor cerebro local" para entrenamiento,
    solo trackea el mejor age para estadísticas.
    """

    def __init__(
        self,
        world_id: int,
        trainer: Trainer,
        on_reset: Callable[[World], None] | None = None,
    ):
        """
        Args:
            world_id: ID del mundo.
            trainer: Trainer con el shared_brain que usan los agentes.
            on_reset: Callback invocado al reiniciarse el mundo.
        """
        self.world_id = world_id
        self._trainer = trainer
        self._on_reset = on_reset

        self.resources = ResourceManager()
        self.agents: list[Agent] = []
        self.time_ms: int = 0
        self.local_best_age: int = 0
        self.occupancy: set[tuple[int, int]] = set()

        self._new_agents: list[Agent] = []
        self.reset()

    def reset(self) -> None:
        """Reinicia el mundo. Agentes reciben copia del shared_brain."""
        self.resources.generate()
        self.agents = [
            Agent(
                x=random.randrange(MAP.width),
                y=random.randrange(MAP.height),
                brain=self._trainer.shared_brain,
                world=self,
            )
            for _ in range(AGENT.initial_count)
        ]
        self.time_ms = 0
        self.local_best_age = 0
        self._new_agents = []
        self._rebuild_occupancy()

        if self._on_reset:
            self._on_reset(self)

    def update(self, trainer: Trainer) -> None:
        """
        Ejecuta un paso de simulación.
        """
        self.resources.update(self.time_ms)
        self._rebuild_occupancy()

        self._new_agents = []
        for agent in self.agents:
            child = agent.step(trainer, dt_ms=TRAIN.dt_ms)
            if child is not None:
                self._new_agents.append(child)

        self.agents = [a for a in self.agents if a.alive]
        self.agents.extend(self._new_agents)

        if len(self.agents) > AGENT.max_per_world:
            self.agents.sort(key=lambda a: a.age)
            self.agents = self.agents[:AGENT.max_per_world]

        self.time_ms += TRAIN.dt_ms

        if not self.agents:
            self.reset()

    def _rebuild_occupancy(self) -> None:
        self.occupancy = {(a.x, a.y) for a in self.agents if a.alive}

    def report_death(self, agent: Agent) -> None:
        """Trackea el mejor age para estadísticas."""
        if agent.age > self.local_best_age:
            self.local_best_age = agent.age

    @property
    def agent_count(self) -> int:
        return len(self.agents)
