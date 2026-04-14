"""
Agente inteligente del simulador.

Percibe su entorno, toma decisiones con su red neuronal,
gestiona hambre/sed, y envía su experiencia al SHARED BRAIN al morir.

v3: Shared learning + visión 7×7 + penalización por quietud.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import numpy as np

from config.settings import AGENT, MAP, TRAIN
from ai.brain import EnhancedBrain
from ai.memory import ExperienceBuffer
from ai.trainer import Trainer

if TYPE_CHECKING:
    from core.world import World


# Mapa de movimientos: índice → (dx, dy)
MOVES = [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)]
#         quieto   arriba    abajo    izq     der    atacar


class Agent:
    """
    Agente autónomo con percepción, necesidades internas y cerebro neuronal.

    CAMBIO v3: Al morir, su experiencia entrena el SHARED BRAIN
    (no su propio cerebro), compartiendo aprendizaje con todos los agentes.
    """

    __slots__ = (
        "x", "y", "hunger", "thirst", "age", "life_span",
        "brain", "buffer", "alive", "_world", "_cfg",
        "_last_action", "_prev_hunger", "_prev_thirst",
    )

    def __init__(
        self,
        x: int,
        y: int,
        brain: EnhancedBrain | None = None,
        world: World | None = None,
        cfg: object = AGENT,
    ):
        self.x = x
        self.y = y
        self.hunger = 100.0
        self.thirst = 100.0
        self.age = 0
        self.life_span = random.uniform(cfg.min_lifespan_ms, cfg.max_lifespan_ms)
        self.brain = brain.copy() if brain else EnhancedBrain()
        self.buffer = ExperienceBuffer()
        self.alive = True
        self._world = world
        self._cfg = cfg
        self._last_action = 0
        self._prev_hunger = 100.0
        self._prev_thirst = 100.0

    # ─── Properties ──────────────────────────────────

    @property
    def stage(self) -> str:
        fraction = self.age / self.life_span if self.life_span > 0 else 1.0
        if fraction < 0.25:
            return "child"
        elif fraction < 0.75:
            return "adult"
        return "elder"

    @property
    def happiness(self) -> float:
        return (self.hunger + self.thirst) / 200.0

    @property
    def fear(self) -> float:
        return 1.0 - self.happiness

    # ─── Percepción ──────────────────────────────────

    def sense(self) -> np.ndarray:
        """
        Vector de observación (61 dimensiones):
            - Visión local 7×7 = 49 valores
            - Estados internos: 4 valores
            - Última acción (one-hot): 6 valores
            - Deltas: 2 valores
        """
        world = self._world
        R = self._cfg.vision_radius  # 3 → 7×7
        vision = []

        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                nx, ny = self.x + dx, self.y + dy
                if 0 <= nx < MAP.width and 0 <= ny < MAP.height:
                    content = world.resources.cell_content(nx, ny)
                    if content != 0:
                        vision.append(content / 3.0)
                    else:
                        occupied = (nx, ny) in world.occupancy and (nx, ny) != (self.x, self.y)
                        vision.append(1.0 if occupied else 0.0)
                else:
                    vision.append(0.0)

        internals = [
            self.hunger / 100.0,
            self.thirst / 100.0,
            self.happiness,
            self.fear,
        ]

        action_onehot = [0.0] * 6
        action_onehot[self._last_action] = 1.0

        delta_hunger = (self.hunger - self._prev_hunger) / 100.0
        delta_thirst = (self.thirst - self._prev_thirst) / 100.0

        obs = vision + internals + action_onehot + [delta_hunger, delta_thirst]
        return np.array(obs, dtype=np.float64)

    # ─── Acción ──────────────────────────────────────

    def step(self, trainer: Trainer, dt_ms: int = TRAIN.dt_ms) -> Agent | None:
        """Percibir → decidir → actuar → registrar experiencia."""
        if not self.alive:
            return None

        if self.age > self.life_span:
            self._die(trainer, died_naturally=True)
            return None

        self._prev_hunger = self.hunger
        self._prev_thirst = self.thirst

        obs = self.sense()
        action, log_prob, cache = self.brain.select_action(obs)
        self._last_action = action

        dx, dy = MOVES[action] if 0 <= action < len(MOVES) else (0, 0)
        self.x = int(np.clip(self.x + dx, 0, MAP.width - 1))
        self.y = int(np.clip(self.y + dy, 0, MAP.height - 1))

        ate = False
        drank = False

        if self._world.resources.has_bush(self.x, self.y):
            consumed = self._world.resources.consume_bush(
                self.x, self.y, self._world.time_ms
            )
            if consumed:
                self.hunger = min(100.0, self.hunger + self._cfg.eat_restore)
                ate = True

        if self._world.resources.has_lake(self.x, self.y):
            self.thirst = min(100.0, self.thirst + self._cfg.drink_restore)
            drank = True

        self.hunger -= self._cfg.hunger_decay
        self.thirst -= self._cfg.thirst_decay

        dist_bush = self._world.resources.nearest_bush_distance(self.x, self.y)
        dist_lake = self._world.resources.nearest_lake_distance(self.x, self.y)

        if self.hunger <= 0 or self.thirst <= 0:
            reward = trainer.compute_reward(
                alive=False, ate=ate, drank=drank, died=True,
                action=action, hunger=self.hunger, thirst=self.thirst,
            )
            self.buffer.push(action, reward, cache)
            self._die(trainer)
            return None

        if action == 5 and self.stage in ("adult", "elder"):
            for other in self._world.agents:
                if other is not self and other.alive and other.x == self.x and other.y == self.y:
                    if random.random() > 0.5:
                        other._die(trainer)
                    else:
                        reward = trainer.compute_reward(
                            alive=False, ate=ate, drank=drank, died=True,
                            action=action, hunger=self.hunger, thirst=self.thirst,
                        )
                        self.buffer.push(action, reward, cache)
                        self._die(trainer)
                        return None
                    break

        reward = trainer.compute_reward(
            alive=True, ate=ate, drank=drank, died=False,
            action=action, hunger=self.hunger, thirst=self.thirst,
            dist_to_bush=dist_bush, dist_to_lake=dist_lake,
        )
        self.buffer.push(action, reward, cache)

        self.age += dt_ms

        child = None
        if self._can_reproduce():
            child = self._reproduce(trainer)

        return child

    # ─── Muerte ──────────────────────────────────────

    def _die(self, trainer: Trainer, died_naturally: bool = False) -> None:
        """
        Al morir: entrena el SHARED BRAIN con su experiencia.

        ANTES: Entrenaba su propio cerebro (que se descartaba).
        AHORA: Entrena trainer.shared_brain → todos los agentes aprenden.
        """
        self.alive = False

        # Entrenar el cerebro COMPARTIDO (no el propio)
        if len(self.buffer) > 0:
            trainer.train_from_buffer(self.buffer)

        # Reportar al mundo para tracking del mejor
        if self._world is not None:
            self._world.report_death(self)

    # ─── Reproducción ────────────────────────────────

    def _can_reproduce(self) -> bool:
        return (
            self.alive
            and self.stage == "adult"
            and self.hunger > self._cfg.reproduce_hunger_threshold
            and self.thirst > self._cfg.reproduce_thirst_threshold
        )

    def _reproduce(self, trainer: Trainer) -> Agent:
        """
        Hijo hereda el SHARED BRAIN actual (no el del padre).

        Esto asegura que el hijo siempre tiene la versión más
        reciente del aprendizaje global, con mutación para diversidad.
        """
        child = Agent(
            x=self.x,
            y=self.y,
            brain=trainer.shared_brain,  # Brain global, no el del padre
            world=self._world,
            cfg=self._cfg,
        )
        child.brain.mutate()
        self.hunger -= self._cfg.reproduce_hunger_cost
        self.thirst -= self._cfg.reproduce_thirst_cost
        return child
