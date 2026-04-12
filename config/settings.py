"""
Configuración centralizada del proyecto Life Game.

Todas las constantes, hiperparámetros y rutas se definen aquí.
Importar desde este módulo en lugar de hardcodear valores.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path


# ──────────────────────────────────────────────
# Rutas del proyecto
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

BEST_BRAIN_FILE = DATA_DIR / "best_brain.npz"
STATS_FILE = DATA_DIR / "stats.npz"


# ──────────────────────────────────────────────
# Configuración del Mapa
# ──────────────────────────────────────────────
@dataclass(frozen=True)
class MapConfig:
    """Dimensiones y parámetros del mapa de simulación."""
    width: int = 100
    height: int = 100
    cell_size: int = 2
    bush_count: int = 150
    lake_count: int = 50
    bush_regen_time_ms: int = 3000


# ──────────────────────────────────────────────
# Configuración de la Ventana (Rendering)
# ──────────────────────────────────────────────
@dataclass(frozen=True)
class DisplayConfig:
    """Configuración de la ventana gráfica."""
    world_cols: int = 4
    world_rows: int = 4
    panel_width: int = 200
    fps: int = 30
    caption: str = "Life Game — Simulador de Agentes Inteligentes"

    @property
    def num_worlds(self) -> int:
        return self.world_cols * self.world_rows

    def world_pixel_size(self, map_cfg: MapConfig) -> tuple[int, int]:
        """Retorna (ancho_px, alto_px) de un solo mundo."""
        w = map_cfg.width * map_cfg.cell_size
        h = map_cfg.height * map_cfg.cell_size
        return w, h

    def screen_size(self, map_cfg: MapConfig) -> tuple[int, int]:
        """Retorna (ancho_total, alto_total) de la ventana."""
        ww, wh = self.world_pixel_size(map_cfg)
        return ww * self.world_cols + self.panel_width, wh * self.world_rows


# ──────────────────────────────────────────────
# Configuración de los Agentes
# ──────────────────────────────────────────────
@dataclass(frozen=True)
class AgentConfig:
    """Parámetros de comportamiento de los agentes."""
    initial_count: int = 30
    max_per_world: int = 1000
    min_lifespan_ms: int = 120_000
    max_lifespan_ms: int = 240_000
    hunger_decay: float = 0.5
    thirst_decay: float = 0.5
    eat_restore: float = 80.0
    drink_restore: float = 80.0
    reproduce_hunger_threshold: float = 70.0
    reproduce_thirst_threshold: float = 70.0
    reproduce_hunger_cost: float = 30.0
    reproduce_thirst_cost: float = 30.0
    vision_radius: int = 2


# ──────────────────────────────────────────────
# Configuración de la Red Neuronal
# ──────────────────────────────────────────────
@dataclass(frozen=True)
class BrainConfig:
    """Hiperparámetros de la red neuronal."""
    input_size: int = 29      # vision(5x5=25) + hunger + thirst + happiness + fear
    hidden1_size: int = 64
    hidden2_size: int = 32
    hidden3_size: int = 16
    output_size: int = 6      # quieto, arriba, abajo, izq, der, atacar
    learning_rate: float = 1e-3
    mutation_sigma: float = 0.05


# ──────────────────────────────────────────────
# Configuración de Entrenamiento
# ──────────────────────────────────────────────
@dataclass(frozen=True)
class TrainConfig:
    """Parámetros del algoritmo REINFORCE."""
    gamma: float = 0.99          # Factor de descuento temporal
    reward_alive: float = 1.0    # Recompensa por step vivo
    reward_eat: float = 5.0      # Recompensa por comer
    reward_drink: float = 5.0    # Recompensa por beber
    reward_death: float = -10.0  # Penalización por morir
    baseline_alpha: float = 0.01 # Tasa de actualización del baseline
    dt_ms: int = 100             # Delta de tiempo por step


# ──────────────────────────────────────────────
# Instancias globales de configuración
# ──────────────────────────────────────────────
MAP = MapConfig()
DISPLAY = DisplayConfig()
AGENT = AgentConfig()
BRAIN = BrainConfig()
TRAIN = TrainConfig()
