"""
Heads-Up Display (HUD) para el panel lateral de estadísticas.

Panel premium con secciones organizadas, barras de progreso,
iconos de estado y mejor organización visual.
"""

from __future__ import annotations

import pygame

from rendering.colors import (
    PANEL_BG, PANEL_ACCENT, TEXT_COLOR, TEXT_HIGHLIGHT, TEXT_WARNING,
    TEXT_RECORD, TEXT_DIM, TEXT_BLUE, TEXT_MAGENTA, TEXT_RED,
    BAR_BG, BAR_GREEN, BAR_YELLOW, BAR_RED,
)


class HUD:
    """
    Panel lateral premium que muestra métricas de entrenamiento.

    Features:
        - Secciones con separadores visuales
        - Barra de progreso para población
        - Colores semánticos (verde=bueno, rojo=peligro)
        - Formato de tiempo legible
    """

    def __init__(self, x: int, width: int, height: int):
        self.x = x
        self.width = width
        self.height = height
        self._font_title = None
        self._font = None
        self._font_small = None
        self._font_big = None
        self._initialized = False

    def _init_fonts(self):
        """Inicializa fuentes (debe llamarse después de pygame.init)."""
        if not self._initialized:
            self._font_title = pygame.font.SysFont("consolas", 16, bold=True)
            self._font = pygame.font.SysFont("consolas", 14)
            self._font_small = pygame.font.SysFont("consolas", 12)
            self._font_big = pygame.font.SysFont("consolas", 22, bold=True)
            self._initialized = True

    def draw(
        self,
        surface: pygame.Surface,
        resets_count: int,
        total_time_ms: int,
        best_age_ms: int,
        total_agents: int,
        total_updates: int,
    ) -> None:
        """Dibuja el panel de estadísticas premium."""
        self._init_fonts()

        # Fondo del panel con gradiente sutil
        pygame.draw.rect(surface, PANEL_BG, (self.x, 0, self.width, self.height))
        # Línea de acento izquierda
        pygame.draw.line(surface, TEXT_HIGHLIGHT, (self.x, 0), (self.x, self.height), 2)

        y = 12

        # ──── Título ────
        y = self._draw_centered("🧬 LIFE GAME", y, self._font_title, TEXT_HIGHLIGHT, surface)
        y = self._draw_centered("Training Monitor", y, self._font_small, TEXT_DIM, surface)
        y += 5
        y = self._draw_separator(y, surface)

        # ──── Récord ────
        y = self._draw_section_header("🏆 RÉCORD", y, surface)
        record_color = TEXT_RECORD if best_age_ms > 10000 else TEXT_COLOR

        record_text = self._format_time(best_age_ms)
        y = self._draw_centered(record_text, y, self._font_big, record_color, surface)
        y = self._draw_centered(f"({best_age_ms:,} ms)", y, self._font_small, TEXT_DIM, surface)
        y += 3
        y = self._draw_separator(y, surface)

        # ──── Tiempo ────
        y = self._draw_section_header("⏱ TIEMPO", y, surface)
        y = self._draw_row("Sesión", self._format_time(total_time_ms), y, TEXT_BLUE, surface)

        total_min = total_time_ms / 60000
        y = self._draw_row("Minutos", f"{total_min:.1f}", y, TEXT_DIM, surface)
        y += 3
        y = self._draw_separator(y, surface)

        # ──── Población ────
        y = self._draw_section_header("👥 POBLACIÓN", y, surface)

        # Barra de población
        pop_ratio = min(total_agents / 500.0, 1.0)  # Max visual = 500
        bar_color = BAR_GREEN if total_agents > 100 else (BAR_YELLOW if total_agents > 30 else BAR_RED)
        y = self._draw_progress_bar(y, pop_ratio, bar_color, surface)

        agents_color = TEXT_HIGHLIGHT if total_agents > 100 else (TEXT_WARNING if total_agents > 30 else TEXT_RED)
        y = self._draw_row("Vivos", str(total_agents), y, agents_color, surface)
        y += 3
        y = self._draw_separator(y, surface)

        # ──── Entrenamiento ────
        y = self._draw_section_header("🧠 ENTRENAMIENTO", y, surface)
        y = self._draw_row("Updates", f"{total_updates:,}", y, TEXT_MAGENTA, surface)
        y = self._draw_row("Resets", f"{resets_count:,}", y, TEXT_BLUE, surface)
        y += 3
        y = self._draw_separator(y, surface)

        # ──── Leyenda ────
        y = self._draw_section_header("📋 LEYENDA", y, surface)
        from rendering.colors import STAGE_COLORS, BUSH_COLOR, LAKE_COLOR
        y = self._draw_legend_dot(y, STAGE_COLORS["child"], "Niño", surface)
        y = self._draw_legend_dot(y, STAGE_COLORS["adult"], "Adulto", surface)
        y = self._draw_legend_dot(y, STAGE_COLORS["elder"], "Anciano", surface)
        y += 3
        y = self._draw_legend_square(y, BUSH_COLOR, "Arbusto", surface)
        y = self._draw_legend_square(y, LAKE_COLOR, "Lago", surface)

    # ─── Helpers de dibujo ────────────────────────────

    def _draw_centered(self, text: str, y: int, font, color, surface) -> int:
        surf = font.render(text, True, color)
        x = self.x + (self.width - surf.get_width()) // 2
        surface.blit(surf, (x, y))
        return y + surf.get_height() + 2

    def _draw_separator(self, y: int, surface) -> int:
        pygame.draw.line(
            surface, PANEL_ACCENT,
            (self.x + 10, y), (self.x + self.width - 10, y), 1,
        )
        return y + 8

    def _draw_section_header(self, title: str, y: int, surface) -> int:
        surf = self._font_title.render(title, True, TEXT_HIGHLIGHT)
        surface.blit(surf, (self.x + 10, y))
        return y + 22

    def _draw_row(self, label: str, value: str, y: int, value_color, surface) -> int:
        label_surf = self._font.render(f"  {label}:", True, TEXT_DIM)
        value_surf = self._font.render(value, True, value_color)
        surface.blit(label_surf, (self.x + 10, y))
        surface.blit(value_surf, (self.x + self.width - value_surf.get_width() - 12, y))
        return y + 18

    def _draw_progress_bar(self, y: int, ratio: float, color, surface) -> int:
        bar_x = self.x + 15
        bar_w = self.width - 30
        bar_h = 8
        # Fondo
        pygame.draw.rect(surface, BAR_BG, (bar_x, y, bar_w, bar_h), border_radius=4)
        # Relleno
        fill_w = int(bar_w * ratio)
        if fill_w > 0:
            pygame.draw.rect(surface, color, (bar_x, y, fill_w, bar_h), border_radius=4)
        return y + bar_h + 5

    def _draw_legend_dot(self, y: int, color, label: str, surface) -> int:
        cx = self.x + 22
        cy = y + 7
        pygame.draw.circle(surface, color, (cx, cy), 5)
        label_surf = self._font_small.render(label, True, TEXT_DIM)
        surface.blit(label_surf, (cx + 12, y + 1))
        return y + 17

    def _draw_legend_square(self, y: int, color, label: str, surface) -> int:
        sx = self.x + 17
        sy = y + 2
        pygame.draw.rect(surface, color, (sx, sy, 10, 10))
        label_surf = self._font_small.render(label, True, TEXT_DIM)
        surface.blit(label_surf, (sx + 17, y + 1))
        return y + 17

    @staticmethod
    def _format_time(ms: int) -> str:
        if ms < 1000:
            return f"{ms}ms"
        seconds = ms / 1000
        if seconds < 60:
            return f"{seconds:.1f}s"
        minutes = seconds / 60
        if minutes < 60:
            return f"{int(minutes)}m {int(seconds % 60)}s"
        hours = minutes / 60
        return f"{int(hours)}h {int(minutes % 60)}m"
