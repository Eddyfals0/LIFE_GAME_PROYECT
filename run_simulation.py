"""
Punto de entrada de simulación interactiva (un solo mundo).

Ejecuta un mundo donde puedes observar agentes inteligentes
sobreviviendo en tiempo real, con cámara libre y click para
agregar agentes.

Uso:
    python run_simulation.py
"""

from __future__ import annotations

import pygame

from config.settings import MAP, DISPLAY
from core.world import World
from ai.trainer import Trainer
from persistence.storage import Storage
from rendering.colors import (
    BLACK, BUSH_COLOR, LAKE_COLOR, BOUNDARY, STAGE_COLORS, TEXT_COLOR,
)
from rendering.camera import Camera


def main():
    """Simulación interactiva de un solo mundo."""

    # ─── Inicializar ─────────────────────────────────
    storage = Storage()
    storage.load()
    trainer = Trainer()

    pygame.init()

    cell_size = 6  # Más grande para un solo mundo
    world_w = MAP.width * cell_size
    world_h = MAP.height * cell_size
    panel_w = 250
    screen_w = world_w + panel_w
    screen_h = world_h

    screen = pygame.display.set_mode((screen_w, screen_h))
    pygame.display.set_caption("Life Game — Simulación Interactiva")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 22)
    camera = Camera(speed=15)

    def get_brain():
        return storage.best_brain

    def on_reset(world: World):
        if world.local_best_brain is not None:
            storage.update_best(world.local_best_age, world.local_best_brain)
        storage.increment_resets()

    world = World(world_id=0, get_global_brain=get_brain, on_reset=on_reset)

    print(f"[Simulation] Mundo iniciado con {world.agent_count} agentes")
    print(f"[Simulation] Controles: WASD = mover cámara, Click = agregar agente")

    # ─── Bucle principal ─────────────────────────────
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = pygame.mouse.get_pos()
                gx = int((mx - camera.offset_x) / cell_size)
                gy = int((my - camera.offset_y) / cell_size)
                if 0 <= gx < MAP.width and 0 <= gy < MAP.height:
                    from core.agent import Agent
                    new_agent = Agent(gx, gy, brain=storage.best_brain, world=world)
                    world.agents.append(new_agent)

        keys = pygame.key.get_pressed()
        camera.handle_input(keys)

        # Actualizar
        world.update(trainer)

        # ─── Dibujar ─────────────────────────────────
        screen.fill(BLACK)

        # Recursos
        for x, y in world.resources.bushes:
            sx, sy = camera.world_to_screen(x, y, cell_size)
            if -cell_size < sx < world_w and -cell_size < sy < world_h:
                pygame.draw.rect(screen, BUSH_COLOR, (sx, sy, cell_size, cell_size))

        for x, y in world.resources.lakes:
            sx, sy = camera.world_to_screen(x, y, cell_size)
            if -cell_size < sx < world_w and -cell_size < sy < world_h:
                pygame.draw.rect(screen, LAKE_COLOR, (sx, sy, cell_size, cell_size))

        # Agentes
        for agent in world.agents:
            color = STAGE_COLORS.get(agent.stage, STAGE_COLORS["adult"])
            sx, sy = camera.world_to_screen(agent.x, agent.y, cell_size)
            if -cell_size < sx < world_w and -cell_size < sy < world_h:
                cx = sx + cell_size // 2
                cy = sy + cell_size // 2
                pygame.draw.circle(screen, color, (cx, cy), cell_size // 2)

        # Panel lateral
        panel_x = world_w
        pygame.draw.rect(screen, (30, 30, 30), (panel_x, 0, panel_w, screen_h))

        info_lines = [
            "═══ SIMULACIÓN ═══",
            "",
            f"Agentes vivos: {world.agent_count}",
            f"Tiempo mundo: {world.time_ms // 1000}s",
            f"Mejor local: {world.local_best_age}ms",
            "",
            f"Récord global: {storage.best_age}ms",
            f"  ({storage.best_age / 1000:.1f}s)",
            "",
            "─── Controles ───",
            "WASD: Mover cámara",
            "Click: Agregar agente",
            "",
            "─── Leyenda ───",
            "● Blanco = Niño",
            "● Rojo = Adulto",
            "● Gris = Anciano",
            "■ Verde = Arbusto",
            "■ Azul = Lago",
        ]

        for i, text in enumerate(info_lines):
            if text:
                surf = font.render(text, True, TEXT_COLOR)
                screen.blit(surf, (panel_x + 10, 10 + i * 22))

        pygame.display.flip()
        clock.tick(30)

    # ─── Guardar al cerrar ───────────────────────────
    if world.local_best_brain is not None:
        storage.update_best(world.local_best_age, world.local_best_brain)
    storage.save()
    pygame.quit()
    print("[Simulation] Sesión finalizada.")


if __name__ == "__main__":
    main()
