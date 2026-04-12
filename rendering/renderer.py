"""
Renderer principal del simulador.

Dibuja la cuadrícula de mundos, recursos y agentes usando Pygame.
Soporta modo headless (sin ventana) para entrenamiento acelerado.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pygame

from config.settings import MAP, DISPLAY
from rendering.colors import (
    BLACK, BUSH_COLOR, LAKE_COLOR, BOUNDARY, STAGE_COLORS,
)
from rendering.hud import HUD

if TYPE_CHECKING:
    from core.world import World


class Renderer:
    """
    Motor de renderizado para la simulación.

    Puede operar en modo visual (con Pygame) o headless (sin ventana).

    Attributes:
        headless: Si True, no crea ventana ni dibuja nada.
        screen: Superficie de Pygame (None si headless).
        clock: Reloj de Pygame para controlar FPS.
    """

    def __init__(self, headless: bool = False):
        self.headless = headless
        self.screen: pygame.Surface | None = None
        self.clock: pygame.time.Clock | None = None
        self.hud: HUD | None = None

        self._cell_size = MAP.cell_size
        self._world_w, self._world_h = DISPLAY.world_pixel_size(MAP)

        if not headless:
            pygame.init()
            screen_w, screen_h = DISPLAY.screen_size(MAP)
            self.screen = pygame.display.set_mode((screen_w, screen_h))
            pygame.display.set_caption(DISPLAY.caption)
            self.clock = pygame.time.Clock()
            self.hud = HUD(
                x=self._world_w * DISPLAY.world_cols,
                width=DISPLAY.panel_width,
                height=screen_h,
            )

    def process_events(self) -> bool:
        """
        Procesa eventos de Pygame.

        Returns:
            True si el programa debe continuar, False si se cerró la ventana.
        """
        if self.headless:
            return True

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
        return True

    def render(
        self,
        worlds: list[World],
        resets_count: int,
        total_time_ms: int,
        best_age_ms: int,
        total_updates: int,
    ) -> None:
        """
        Dibuja un frame completo: todos los mundos + HUD.

        Args:
            worlds: Lista de mundos a renderizar.
            resets_count: Número de mundos reiniciados.
            total_time_ms: Tiempo total de entrenamiento.
            best_age_ms: Mejor récord de supervivencia.
            total_updates: Updates de entrenamiento realizados.
        """
        if self.headless:
            return

        self.screen.fill(BLACK)

        total_agents = 0
        for idx, world in enumerate(worlds):
            row, col = divmod(idx, DISPLAY.world_cols)
            ox = col * self._world_w
            oy = row * self._world_h
            self._draw_world(world, ox, oy)
            total_agents += world.agent_count

        # Panel HUD
        self.hud.draw(
            surface=self.screen,
            resets_count=resets_count,
            total_time_ms=total_time_ms,
            best_age_ms=best_age_ms,
            total_agents=total_agents,
            total_updates=total_updates,
        )

        pygame.display.flip()
        self.clock.tick(DISPLAY.fps)

    def _draw_world(self, world: World, ox: int, oy: int) -> None:
        """Dibuja un mundo individual en la posición (ox, oy)."""
        cs = self._cell_size

        # Arbustos
        for x, y in world.resources.bushes:
            pygame.draw.rect(
                self.screen, BUSH_COLOR,
                (ox + x * cs, oy + y * cs, cs, cs),
            )

        # Lagos
        for x, y in world.resources.lakes:
            pygame.draw.rect(
                self.screen, LAKE_COLOR,
                (ox + x * cs, oy + y * cs, cs, cs),
            )

        # Agentes
        for agent in world.agents:
            color = STAGE_COLORS.get(agent.stage, STAGE_COLORS["adult"])
            cx = ox + agent.x * cs + cs // 2
            cy = oy + agent.y * cs + cs // 2
            pygame.draw.circle(self.screen, color, (cx, cy), max(cs // 2, 1))

        # Borde del mundo
        pygame.draw.rect(
            self.screen, BOUNDARY,
            (ox, oy, self._world_w, self._world_h), 1,
        )

    def cleanup(self) -> None:
        """Libera recursos de Pygame."""
        if not self.headless:
            pygame.quit()
