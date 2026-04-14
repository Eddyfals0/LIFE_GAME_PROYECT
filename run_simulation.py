"""
Punto de entrada de simulación interactiva (un solo mundo).

Ejecuta un mundo donde puedes observar agentes inteligentes
sobreviviendo en tiempo real. Click para agregar agentes.

v3: Usa shared learning del Trainer.

Uso:
    python run_simulation.py
"""

from __future__ import annotations

import sys

# Forzar UTF-8 en Windows
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import pygame

from config.settings import MAP
from core.world import World
from ai.trainer import Trainer
from persistence.storage import Storage
from rendering.colors import (
    BLACK, BUSH_COLOR, LAKE_COLOR, STAGE_COLORS, TEXT_COLOR,
    PANEL_BG, TEXT_HIGHLIGHT, TEXT_DIM,
)


def main():
    """Simulación interactiva de un solo mundo."""

    storage = Storage()
    storage.load()

    loaded_brain = storage.load_brain()
    trainer = Trainer(shared_brain=loaded_brain)

    pygame.init()

    cell_size = 6
    world_w = MAP.width * cell_size
    world_h = MAP.height * cell_size
    panel_w = 250
    screen_w = world_w + panel_w
    screen_h = world_h

    screen = pygame.display.set_mode((screen_w, screen_h))
    pygame.display.set_caption("Life Game — Simulación Interactiva")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16)
    font_title = pygame.font.SysFont("consolas", 16, bold=True)

    def on_reset(world: World):
        storage.update_best_age(world.local_best_age)
        storage.increment_resets()

    world = World(world_id=0, trainer=trainer, on_reset=on_reset)

    print(f"[Simulation] Mundo iniciado con {world.agent_count} agentes")
    print(f"[Simulation] Click = agregar agente")

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = pygame.mouse.get_pos()
                gx = int(mx / cell_size)
                gy = int(my / cell_size)
                if 0 <= gx < MAP.width and 0 <= gy < MAP.height:
                    from core.agent import Agent
                    new_agent = Agent(gx, gy, brain=trainer.shared_brain, world=world)
                    world.agents.append(new_agent)

        world.update(trainer)

        # ─── Dibujar ─────────────────────────────────
        screen.fill(BLACK)

        for x, y in world.resources.bushes:
            sx, sy = x * cell_size, y * cell_size
            pygame.draw.rect(screen, BUSH_COLOR, (sx, sy, cell_size, cell_size))

        for x, y in world.resources.lakes:
            sx, sy = x * cell_size, y * cell_size
            pygame.draw.rect(screen, LAKE_COLOR, (sx, sy, cell_size, cell_size))

        for agent in world.agents:
            color = STAGE_COLORS.get(agent.stage, STAGE_COLORS["adult"])
            sx, sy = agent.x * cell_size, agent.y * cell_size
            cx = sx + cell_size // 2
            cy = sy + cell_size // 2
            pygame.draw.circle(screen, color, (cx, cy), cell_size // 2)

        # Panel lateral
        panel_x = world_w
        pygame.draw.rect(screen, PANEL_BG, (panel_x, 0, panel_w, screen_h))

        y = 10

        def draw_text(text, color=TEXT_COLOR, bold=False):
            nonlocal y
            f = font_title if bold else font
            surf = f.render(text, True, color)
            screen.blit(surf, (panel_x + 10, y))
            y += 20

        draw_text("🧬 SIMULACIÓN", TEXT_HIGHLIGHT, bold=True)
        y += 5
        draw_text(f"Agentes: {world.agent_count}")
        draw_text(f"Tiempo:  {world.time_ms // 1000}s")
        draw_text(f"Mejor:   {world.local_best_age}ms")
        y += 5
        draw_text(f"Récord:  {storage.best_age}ms", TEXT_HIGHLIGHT)
        draw_text(f"Updates: {trainer.total_updates:,}")
        y += 10
        draw_text("── Controles ──", TEXT_DIM)
        draw_text("Click: Agregar agente")
        y += 10
        draw_text("── Leyenda ──", TEXT_DIM)
        draw_text("● Blanco = Niño")
        draw_text("● Rojo = Adulto")
        draw_text("● Gris = Anciano")
        draw_text("■ Verde = Arbusto")
        draw_text("■ Azul = Lago")

        pygame.display.flip()
        clock.tick(30)

    # Guardar
    storage.update_best_age(world.local_best_age)
    storage.save(brain=trainer.shared_brain)
    pygame.quit()
    print("[Simulation] Sesión finalizada.")


if __name__ == "__main__":
    main()
