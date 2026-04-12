"""
Heads-Up Display (HUD) para el panel lateral de estadísticas.

Muestra información del entrenamiento: mundos creados, tiempos,
récord, y más métricas.
"""

from __future__ import annotations

import pygame

from rendering.colors import PANEL_BG, TEXT_COLOR, TEXT_HIGHLIGHT


class HUD:
    """
    Panel lateral que muestra métricas de entrenamiento.

    Attributes:
        x: Posición horizontal del panel.
        width: Ancho del panel en píxeles.
        height: Alto del panel en píxeles.
    """

    def __init__(self, x: int, width: int, height: int):
        self.x = x
        self.width = width
        self.height = height
        self._font = pygame.font.SysFont(None, 24)
        self._font_small = pygame.font.SysFont(None, 18)

    def draw(
        self,
        surface: pygame.Surface,
        resets_count: int,
        total_time_ms: int,
        best_age_ms: int,
        total_agents: int,
        total_updates: int,
    ) -> None:
        """
        Dibuja el panel de estadísticas.

        Args:
            surface: Superficie de pygame donde dibujar.
            resets_count: Número total de mundos reiniciados.
            total_time_ms: Tiempo total de entrenamiento (ms).
            best_age_ms: Mejor tiempo de vida registrado (ms).
            total_agents: Número actual de agentes vivos.
            total_updates: Número de actualizaciones de red realizadas.
        """
        # Fondo del panel
        pygame.draw.rect(surface, PANEL_BG, (self.x, 0, self.width, self.height))

        lines = [
            ("═══ ESTADÍSTICAS ═══", TEXT_HIGHLIGHT),
            ("", TEXT_COLOR),
            (f"Mundos creados: {resets_count}", TEXT_COLOR),
            ("", TEXT_COLOR),
            ("─── Tiempo Global ───", TEXT_HIGHLIGHT),
            (f"  {total_time_ms // 1000} s", TEXT_COLOR),
            (f"  {total_time_ms // 60000} min", TEXT_COLOR),
            ("", TEXT_COLOR),
            ("─── Mejor Récord ───", TEXT_HIGHLIGHT),
            (f"  {best_age_ms} ms", TEXT_COLOR),
            (f"  {best_age_ms / 1000:.2f} s", TEXT_COLOR),
            (f"  {best_age_ms / 60000:.2f} min", TEXT_COLOR),
            ("", TEXT_COLOR),
            ("─── Población ───", TEXT_HIGHLIGHT),
            (f"  Agentes vivos: {total_agents}", TEXT_COLOR),
            ("", TEXT_COLOR),
            ("─── Entrenamiento ───", TEXT_HIGHLIGHT),
            (f"  Updates: {total_updates}", TEXT_COLOR),
        ]

        y_offset = 10
        for text, color in lines:
            if text:
                surf = self._font.render(text, True, color)
                surface.blit(surf, (self.x + 10, y_offset))
            y_offset += 22
