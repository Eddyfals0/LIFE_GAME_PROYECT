"""
Punto de entrada: Entrenamiento multi-mundo con interfaz gráfica.

v3: Shared learning — TODOS los agentes entrenan el MISMO cerebro.

Uso:
    python run_training.py                # Modo visual (con ventana)
    python run_training.py --headless     # Modo sin ventana
"""

from __future__ import annotations

import sys
import time

# Forzar UTF-8 en Windows
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import pygame

from config.settings import DISPLAY
from core.world import World
from ai.trainer import Trainer
from persistence.storage import Storage
from rendering.renderer import Renderer


# ── ANSI colors ──
class C:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    BLUE    = "\033[94m"
    CYAN    = "\033[96m"
    RED     = "\033[91m"
    MAGENTA = "\033[95m"


def fmt_time(ms: int) -> str:
    if ms < 1000: return f"{ms}ms"
    s = ms / 1000
    if s < 60: return f"{s:.1f}s"
    m = s / 60
    if m < 60: return f"{m:.1f}m"
    return f"{m / 60:.1f}h"


def main():
    headless = "--headless" in sys.argv

    # ─── Inicializar ─────────────────────────────────
    storage = Storage()
    storage.load()

    # Cargar o crear shared brain
    loaded_brain = storage.load_brain()
    trainer = Trainer(shared_brain=loaded_brain)

    renderer = Renderer(headless=headless)

    def on_world_reset(world: World):
        was_new = storage.update_best_age(world.local_best_age)
        if was_new:
            print(
                f"  {C.YELLOW}⚡ Nuevo récord en W{world.world_id:02d}: "
                f"{C.BOLD}{fmt_time(storage.best_age)}{C.RESET}"
            )
            # Guardar shared brain cuando hay nuevo récord
            storage.save_brain(trainer.shared_brain)
        storage.increment_resets()

    # Crear mundos
    worlds = [
        World(world_id=i, trainer=trainer, on_reset=on_world_reset)
        for i in range(DISPLAY.num_worlds)
    ]

    mode = f"{C.RED}headless{C.RESET}" if headless else f"{C.GREEN}visual{C.RESET}"
    print(f"""
{C.CYAN}{C.BOLD}  ╔═══════════════════════════════════════╗
  ║  🧬 LIFE GAME — Shared Learning v3  ║
  ╚═══════════════════════════════════════╝{C.RESET}

  {C.DIM}Modo:{C.RESET}   {mode}
  {C.DIM}Mundos:{C.RESET} {DISPLAY.num_worlds}
  {C.DIM}Récord:{C.RESET} {C.YELLOW}{fmt_time(storage.best_age)}{C.RESET}
  {C.DIM}Resets:{C.RESET} {storage.resets_count:,}
  {C.GREEN}▶ Todos los agentes entrenan el MISMO cerebro{C.RESET}
""")

    if not headless:
        pygame.init()

    start_ticks = pygame.time.get_ticks() if not headless else 0
    start_time = time.time()

    running = True
    step_count = 0
    last_log_time = start_time

    try:
        while running:
            running = renderer.process_events()

            for world in worlds:
                world.update(trainer)

            if headless:
                elapsed_ms = int((time.time() - start_time) * 1000)
            else:
                elapsed_ms = pygame.time.get_ticks() - start_ticks

            total_time_ms = storage.cumulative_time_ms + elapsed_ms

            renderer.render(
                worlds=worlds,
                resets_count=storage.resets_count,
                total_time_ms=total_time_ms,
                best_age_ms=storage.best_age,
                total_updates=trainer.total_updates,
            )

            step_count += 1

            now = time.time()
            if headless and now - last_log_time >= 5.0:
                total_agents = sum(w.agent_count for w in worlds)
                speed = step_count / (now - start_time)
                print(
                    f"  {C.DIM}[{fmt_time(elapsed_ms)}]{C.RESET} "
                    f"📊 {step_count:>7,} steps "
                    f"{C.DIM}│{C.RESET} 🏆 {C.YELLOW}{fmt_time(storage.best_age)}{C.RESET} "
                    f"{C.DIM}│{C.RESET} 👥 {total_agents} "
                    f"{C.DIM}│{C.RESET} ⚡ {speed:.0f}/s "
                    f"{C.DIM}│{C.RESET} 🧠 {trainer.total_updates:,}"
                )
                last_log_time = now

    except KeyboardInterrupt:
        print(f"\n  {C.YELLOW}⏸  Interrumpido.{C.RESET}")

    # ─── Guardar al cerrar ───────────────────────────
    if headless:
        final_elapsed = int((time.time() - start_time) * 1000)
    else:
        final_elapsed = pygame.time.get_ticks() - start_ticks

    # Recoger best ages de cada mundo
    for world in worlds:
        storage.update_best_age(world.local_best_age)

    storage.save(brain=trainer.shared_brain, elapsed_ms=final_elapsed)
    renderer.cleanup()

    print(f"""
{C.CYAN}{C.BOLD}  ╔═══════════════════════════════════════╗
  ║       🧬 Sesión finalizada 🧬        ║
  ╚═══════════════════════════════════════╝{C.RESET}

  {C.BOLD}⏱  Sesión:{C.RESET}      {fmt_time(final_elapsed)}
  {C.BOLD}🕐 Acumulado:{C.RESET}   {fmt_time(storage.cumulative_time_ms)}
  {C.YELLOW}{C.BOLD}🏆 Récord:{C.RESET}      {C.YELLOW}{fmt_time(storage.best_age)}{C.RESET}
  {C.BOLD}🔄 Resets:{C.RESET}      {storage.resets_count:,}
  {C.BOLD}🧠 Updates:{C.RESET}     {trainer.total_updates:,}
  {C.GREEN}✓ Guardado en data/{C.RESET}
""")


if __name__ == "__main__":
    main()
