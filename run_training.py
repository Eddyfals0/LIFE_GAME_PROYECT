"""
Punto de entrada principal: Entrenamiento multi-mundo.

Ejecuta 16 mundos en paralelo donde agentes inteligentes
aprenden a sobrevivir mediante aprendizaje reforzado (REINFORCE).

Uso:
    python run_training.py                # Modo visual (con ventana)
    python run_training.py --headless     # Modo sin ventana (más rápido)
"""

from __future__ import annotations

import sys
import time

import pygame

from config.settings import DISPLAY
from core.world import World
from ai.trainer import Trainer
from persistence.storage import Storage
from rendering.renderer import Renderer


def main():
    """Bucle principal de entrenamiento."""

    # ─── Parsear argumentos ──────────────────────────
    headless = "--headless" in sys.argv

    # ─── Inicializar componentes ─────────────────────
    storage = Storage()
    storage.load()

    trainer = Trainer()
    renderer = Renderer(headless=headless)

    def get_global_brain():
        return storage.best_brain

    def on_world_reset(world: World):
        # Actualizar récord global si el mundo tenía uno mejor
        if world.local_best_brain is not None:
            was_new = storage.update_best(world.local_best_age, world.local_best_brain)
            if was_new:
                print(f"[World {world.world_id}] ¡Nuevo récord global: {storage.best_age} ms!")
        storage.increment_resets()

    # Crear mundos
    worlds = [
        World(
            world_id=i,
            get_global_brain=get_global_brain,
            on_reset=on_world_reset,
        )
        for i in range(DISPLAY.num_worlds)
    ]

    print(f"[Training] Iniciando con {DISPLAY.num_worlds} mundos")
    print(f"[Training] Modo: {'headless' if headless else 'visual'}")
    print(f"[Training] Récord previo: {storage.best_age} ms")
    print(f"[Training] Resets acumulados: {storage.resets_count}")

    if not headless:
        pygame.init()

    start_ticks = pygame.time.get_ticks() if not headless else 0
    start_time = time.time()

    # ─── Bucle principal ─────────────────────────────
    running = True
    step_count = 0

    try:
        while running:
            # Eventos
            running = renderer.process_events()

            # Actualizar todos los mundos
            for world in worlds:
                world.update(trainer)

            # Calcular tiempos
            if headless:
                elapsed_ms = int((time.time() - start_time) * 1000)
            else:
                elapsed_ms = pygame.time.get_ticks() - start_ticks

            total_time_ms = storage.cumulative_time_ms + elapsed_ms

            # Renderizar
            renderer.render(
                worlds=worlds,
                resets_count=storage.resets_count,
                total_time_ms=total_time_ms,
                best_age_ms=storage.best_age,
                total_updates=trainer.total_updates,
            )

            step_count += 1

            # Logging periódico en modo headless
            if headless and step_count % 1000 == 0:
                total_agents = sum(w.agent_count for w in worlds)
                print(
                    f"[Step {step_count}] "
                    f"Tiempo: {total_time_ms // 1000}s | "
                    f"Récord: {storage.best_age}ms | "
                    f"Agentes: {total_agents} | "
                    f"Resets: {storage.resets_count} | "
                    f"Updates: {trainer.total_updates}"
                )

    except KeyboardInterrupt:
        print("\n[Training] Interrumpido por el usuario.")

    # ─── Persistencia al cerrar ──────────────────────
    if headless:
        final_elapsed = int((time.time() - start_time) * 1000)
    else:
        final_elapsed = pygame.time.get_ticks() - start_ticks

    # Recoger mejores de cada mundo antes de guardar
    for world in worlds:
        if world.local_best_brain is not None:
            storage.update_best(world.local_best_age, world.local_best_brain)

    storage.save(elapsed_ms=final_elapsed)
    renderer.cleanup()

    print(f"\n[Training] Sesión finalizada.")
    print(f"  Tiempo sesión: {final_elapsed // 1000}s")
    print(f"  Tiempo acumulado: {storage.cumulative_time_ms // 1000}s")
    print(f"  Mejor récord: {storage.best_age}ms")
    print(f"  Total resets: {storage.resets_count}")
    print(f"  Total updates: {trainer.total_updates}")


if __name__ == "__main__":
    main()
