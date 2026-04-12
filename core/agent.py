"""
Agente inteligente del simulador.

Un agente percibe su entorno inmediato, toma decisiones con su red neuronal,
gestiona sus necesidades fisiológicas (hambre/sed/emociones) y acumula
experiencia para entrenamiento REINFORCE.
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

    Attributes:
        x, y: Posición en el mapa.
        hunger: Nivel de hambre [0–100]. Si llega a 0, muere.
        thirst: Nivel de sed [0–100]. Si llega a 0, muere.
        age: Edad en milisegundos simulados.
        life_span: Duración máxima de vida (ms) asignada al nacer.
        brain: Red neuronal que controla las decisiones.
        buffer: Buffer de experiencia para REINFORCE.
        alive: Si el agente está vivo.
    """

    __slots__ = (
        "x", "y", "hunger", "thirst", "age", "life_span",
        "brain", "buffer", "alive", "_world", "_cfg",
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

    # ─── Properties ──────────────────────────────────

    @property
    def stage(self) -> str:
        """Etapa de vida: 'child', 'adult', o 'elder'."""
        fraction = self.age / self.life_span if self.life_span > 0 else 1.0
        if fraction < 0.25:
            return "child"
        elif fraction < 0.75:
            return "adult"
        return "elder"

    @property
    def happiness(self) -> float:
        """Valor de felicidad derivado de hambre + sed [0–1]."""
        return (self.hunger + self.thirst) / 200.0

    @property
    def fear(self) -> float:
        """Valor de miedo (inverso de felicidad) [0–1]."""
        return 1.0 - self.happiness

    # ─── Percepción ──────────────────────────────────

    def sense(self) -> np.ndarray:
        """
        Construye el vector de observación del agente.

        Componentes:
            - Visión local: cuadrícula (2R+1)² alrededor del agente.
              Cada celda codificada como: 0=vacío, 1=arbusto, 2=lago, 3=otro agente.
              Normalizado a [0, 1].
            - Estados internos: hunger/100, thirst/100.
            - Emociones: happiness, fear.

        Returns:
            Vector numpy de dimensión BRAIN.input_size.
        """
        world = self._world
        R = self._cfg.vision_radius
        vision = []

        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                nx, ny = self.x + dx, self.y + dy
                if 0 <= nx < MAP.width and 0 <= ny < MAP.height:
                    # Comprobar recursos
                    content = world.resources.cell_content(nx, ny)
                    if content != 0:
                        vision.append(content / 3.0)
                    else:
                        # Comprobar otros agentes
                        occupied = any(
                            a.alive and a.x == nx and a.y == ny
                            for a in world.agents if a is not self
                        )
                        vision.append(1.0 if occupied else 0.0)
                else:
                    vision.append(0.0)  # Fuera del mapa

        internals = [
            self.hunger / 100.0,
            self.thirst / 100.0,
            self.happiness,
            self.fear,
        ]

        return np.array(vision + internals, dtype=np.float64)

    # ─── Acción ──────────────────────────────────────

    def step(self, trainer: Trainer, dt_ms: int = TRAIN.dt_ms) -> Agent | None:
        """
        Ejecuta un paso completo: percibir → decidir → actuar → actualizar.

        Args:
            trainer: Instancia del entrenador para calcular rewards.
            dt_ms: Incremento de tiempo simulado.

        Returns:
            Un nuevo Agent hijo si se reprodujo, o None.
        """
        if not self.alive:
            return None

        # Muerte por vejez
        if self.age > self.life_span:
            self._die(trainer, died_naturally=True)
            return None

        # Percibir
        obs = self.sense()

        # Decidir
        action, log_prob, cache = self.brain.select_action(obs)

        # Moverse
        dx, dy = MOVES[action] if 0 <= action < len(MOVES) else (0, 0)
        self.x = int(np.clip(self.x + dx, 0, MAP.width - 1))
        self.y = int(np.clip(self.y + dy, 0, MAP.height - 1))

        # Interactuar con recursos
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

        # Decaimiento natural
        self.hunger -= self._cfg.hunger_decay
        self.thirst -= self._cfg.thirst_decay

        # ¿Murió?
        if self.hunger <= 0 or self.thirst <= 0:
            reward = trainer.compute_reward(alive=False, ate=ate, drank=drank, died=True)
            self.buffer.push(action, log_prob, reward, cache)
            self._die(trainer)
            return None

        # Combate (acción 5)
        if action == 5 and self.stage in ("adult", "elder"):
            for other in self._world.agents:
                if other is not self and other.alive and other.x == self.x and other.y == self.y:
                    if random.random() > 0.5:
                        other._die(trainer)
                    else:
                        reward = trainer.compute_reward(alive=False, ate=ate, drank=drank, died=True)
                        self.buffer.push(action, log_prob, reward, cache)
                        self._die(trainer)
                        return None
                    break

        # Registrar experiencia
        reward = trainer.compute_reward(alive=True, ate=ate, drank=drank, died=False)
        self.buffer.push(action, log_prob, reward, cache)

        # Envejecer
        self.age += dt_ms

        # Reproducción
        child = None
        if self._can_reproduce():
            child = self._reproduce()

        return child

    # ─── Muerte ──────────────────────────────────────

    def _die(self, trainer: Trainer, died_naturally: bool = False) -> None:
        """Marca al agente como muerto y actualiza su cerebro con la experiencia."""
        self.alive = False

        # Entrenar con la experiencia acumulada
        if len(self.buffer) > 0:
            trainer.update_agent(self.brain, self.buffer)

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

    def _reproduce(self) -> Agent:
        """Crea un hijo con cerebro mutado."""
        child = Agent(
            x=self.x,
            y=self.y,
            brain=self.brain,
            world=self._world,
            cfg=self._cfg,
        )
        child.brain.mutate()
        self.hunger -= self._cfg.reproduce_hunger_cost
        self.thirst -= self._cfg.reproduce_thirst_cost
        return child
