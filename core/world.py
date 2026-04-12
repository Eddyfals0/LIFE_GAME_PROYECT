"""
Mundo simulado individual.

Cada mundo contiene sus propios recursos y agentes, y se actualiza
independientemente. Cuando todos los agentes mueren, el mundo se
reinicia preservando el mejor cerebro encontrado.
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

    Attributes:
        world_id: Identificador numérico del mundo.
        resources: Gestor de recursos (arbustos/lagos).
        agents: Lista de agentes activos.
        time_ms: Tiempo transcurrido en este mundo (ms).
        local_best_age: Mejor tiempo de vida de un agente en este mundo.
        local_best_brain: Cerebro del mejor agente local.
    """

    def __init__(
        self,
        world_id: int,
        get_global_brain: Callable[[], EnhancedBrain | None],
        on_reset: Callable[[World], None] | None = None,
    ):
        """
        Args:
            world_id: ID del mundo.
            get_global_brain: Callback para obtener el mejor cerebro global.
            on_reset: Callback invocado al reiniciarse el mundo.
        """
        self.world_id = world_id
        self._get_global_brain = get_global_brain
        self._on_reset = on_reset

        self.resources = ResourceManager()
        self.agents: list[Agent] = []
        self.time_ms: int = 0
        self.local_best_age: int = 0
        self.local_best_brain: EnhancedBrain | None = None

        self._new_agents: list[Agent] = []
        self.reset()

    def reset(self) -> None:
        """Reinicia el mundo con nuevos recursos y agentes."""
        brain = self._get_global_brain()

        self.resources.generate()
        self.agents = [
            Agent(
                x=random.randrange(MAP.width),
                y=random.randrange(MAP.height),
                brain=brain,
                world=self,
            )
            for _ in range(AGENT.initial_count)
        ]
        self.time_ms = 0
        self.local_best_age = 0
        self.local_best_brain = brain.copy() if brain else None
        self._new_agents = []

        if self._on_reset:
            self._on_reset(self)

    def update(self, trainer: Trainer) -> None:
        """
        Ejecuta un paso de simulación:
        1. Regenera recursos.
        2. Cada agente ejecuta su step.
        3. Limpia muertos y agrega hijos.
        4. Si todos murieron, reinicia.
        """
        # Regenerar arbustos
        self.resources.update(self.time_ms)

        # Steps de agentes
        self._new_agents = []
        for agent in self.agents:
            child = agent.step(trainer, dt_ms=TRAIN.dt_ms)
            if child is not None:
                self._new_agents.append(child)

        # Limpiar muertos y agregar hijos
        self.agents = [a for a in self.agents if a.alive]
        self.agents.extend(self._new_agents)

        # Cap de población
        if len(self.agents) > AGENT.max_per_world:
            self.agents.sort(key=lambda a: a.age)
            self.agents = self.agents[:AGENT.max_per_world]

        self.time_ms += TRAIN.dt_ms

        # Si todos murieron, reiniciar
        if not self.agents:
            self.reset()

    def report_death(self, agent: Agent) -> None:
        """
        Invocado cuando un agente muere, para trackear el mejor.

        Si el agente vivió más que el mejor local, se actualiza
        la referencia del mejor cerebro local.
        """
        if agent.age > self.local_best_age:
            self.local_best_age = agent.age
            self.local_best_brain = agent.brain.copy()

    @property
    def agent_count(self) -> int:
        return len(self.agents)
