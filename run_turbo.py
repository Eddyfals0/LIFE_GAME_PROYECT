"""
🚀 Modo TURBO: Entrenamiento de alto rendimiento en consola.

v3: Shared learning — TODOS los agentes entrenan el MISMO cerebro.
Sin Pygame, sin gráficos, máxima velocidad.

Uso:
    python run_turbo.py                    # 64 mundos, default
    python run_turbo.py --worlds 128       # Más mundos
    python run_turbo.py --save-interval 30 # Guardar cada 30s
"""

from __future__ import annotations

import sys
import time
import os

# Forzar UTF-8 en Windows
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from config.settings import TRAIN
from core.world import World
from ai.trainer import Trainer
from persistence.storage import Storage


class C:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    RED     = "\033[91m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    BLUE    = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN    = "\033[96m"
    WHITE   = "\033[97m"

    @staticmethod
    def sparkline(values: list, width: int = 20) -> str:
        blocks = " ▁▂▃▄▅▆▇█"
        if not values:
            return " " * width
        recent = values[-width:]
        if len(recent) < width:
            recent = [0.0] * (width - len(recent)) + recent
        mn, mx = min(recent), max(recent)
        rng = mx - mn if mx > mn else 1
        result = ""
        for v in recent:
            idx = int((v - mn) / rng * (len(blocks) - 1))
            result += blocks[idx]
        return result


def parse_args() -> dict:
    args = {"num_worlds": 64, "save_interval": 60}
    argv = sys.argv[1:]
    i = 0
    while i < len(argv):
        if argv[i] == "--worlds" and i + 1 < len(argv):
            args["num_worlds"] = int(argv[i + 1])
            i += 2
        elif argv[i] == "--save-interval" and i + 1 < len(argv):
            args["save_interval"] = int(argv[i + 1])
            i += 2
        else:
            i += 1
    return args


def fmt_time(ms: int) -> str:
    if ms < 1000: return f"{ms}ms"
    s = ms / 1000
    if s < 60: return f"{s:.1f}s"
    m = s / 60
    if m < 60: return f"{m:.1f}m"
    return f"{m / 60:.1f}h"


def fmt_num(n: int) -> str:
    if n >= 1_000_000: return f"{n / 1_000_000:.1f}M"
    if n >= 1_000: return f"{n / 1_000:.1f}K"
    return str(n)


def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def move_home():
    print("\033[H", end="")


def print_dashboard(
    step, elapsed_s, storage, trainer, worlds, sps,
    record_hist, agents_hist, last_rec_step, cur_step,
):
    total_agents = sum(w.agent_count for w in worlds)
    total_time_ms = storage.cumulative_time_ms + int(elapsed_s * 1000)
    avg_agents = sum(agents_hist[-100:]) / max(len(agents_hist[-100:]), 1)

    best_w = max(worlds, key=lambda w: w.local_best_age)
    worst_w = min(worlds, key=lambda w: w.agent_count)

    recent_record = (cur_step - last_rec_step) < 500
    rec_ind = f" {C.YELLOW}⚡ NUEVO!{C.RESET}" if recent_record else ""

    move_home()
    print(f"""
{C.CYAN}{C.BOLD}  ╔════════════════════════════════════════════════════════════╗
  ║         🧬  TURBO TRAINING v3 — SHARED LEARNING  🧬     ║
  ╠════════════════════════════════════════════════════════════╣{C.RESET}
  {C.CYAN}║{C.RESET}                                                            {C.CYAN}║{C.RESET}
  {C.CYAN}║{C.RESET}  {C.BOLD}⏱  Sesión:{C.RESET}   {fmt_time(int(elapsed_s * 1000)):>10}   {C.DIM}│{C.RESET}  {C.BOLD}📊 Steps:{C.RESET}  {fmt_num(step):>8}       {C.CYAN}║{C.RESET}
  {C.CYAN}║{C.RESET}  {C.BOLD}🕐 Total:{C.RESET}    {fmt_time(total_time_ms):>10}   {C.DIM}│{C.RESET}  {C.BOLD}⚡ Speed:{C.RESET}  {sps:>6.0f}/s       {C.CYAN}║{C.RESET}
  {C.CYAN}║{C.RESET}                                                            {C.CYAN}║{C.RESET}
  {C.CYAN}╠═══════════════════════ RÉCORD ═══════════════════════════════╣{C.RESET}
  {C.CYAN}║{C.RESET}                                                            {C.CYAN}║{C.RESET}
  {C.CYAN}║{C.RESET}  {C.YELLOW}{C.BOLD}🏆 Mejor Récord: {fmt_time(storage.best_age):>12}{C.RESET}{rec_ind:<29}{C.CYAN}║{C.RESET}
  {C.CYAN}║{C.RESET}  {C.DIM}   Tendencia:{C.RESET}  {C.YELLOW}{C.sparkline(record_hist, 30)}{C.RESET}          {C.CYAN}║{C.RESET}
  {C.CYAN}║{C.RESET}                                                            {C.CYAN}║{C.RESET}
  {C.CYAN}╠═══════════════════ POBLACIÓN ═══════════════════════════════╣{C.RESET}
  {C.CYAN}║{C.RESET}                                                            {C.CYAN}║{C.RESET}
  {C.CYAN}║{C.RESET}  {C.GREEN}👥 Agentes vivos:{C.RESET}  {total_agents:>6}  {C.DIM}(avg: {avg_agents:.0f}){C.RESET}               {C.CYAN}║{C.RESET}
  {C.CYAN}║{C.RESET}  {C.DIM}   Tendencia:{C.RESET}  {C.GREEN}{C.sparkline(agents_hist, 30)}{C.RESET}          {C.CYAN}║{C.RESET}
  {C.CYAN}║{C.RESET}                                                            {C.CYAN}║{C.RESET}
  {C.CYAN}║{C.RESET}  {C.BLUE}🌍 Mundos activos:    {len(worlds):>4}{C.RESET}                               {C.CYAN}║{C.RESET}
  {C.CYAN}║{C.RESET}  {C.BLUE}🔄 Resets totales:   {fmt_num(storage.resets_count):>6}{C.RESET}                               {C.CYAN}║{C.RESET}
  {C.CYAN}║{C.RESET}  {C.MAGENTA}🧠 NN Updates:      {fmt_num(trainer.total_updates):>6}{C.RESET}  {C.DIM}(100% útiles){C.RESET}          {C.CYAN}║{C.RESET}
  {C.CYAN}║{C.RESET}                                                            {C.CYAN}║{C.RESET}
  {C.CYAN}╠═══════════════════ TOP MUNDOS ══════════════════════════════╣{C.RESET}
  {C.CYAN}║{C.RESET}                                                            {C.CYAN}║{C.RESET}
  {C.CYAN}║{C.RESET}  {C.GREEN}🥇 Mejor:{C.RESET}  W{best_w.world_id:>02}  {C.DIM}│{C.RESET}  age={fmt_time(best_w.local_best_age)}  agents={best_w.agent_count:<6} {C.CYAN}║{C.RESET}
  {C.CYAN}║{C.RESET}  {C.RED}🥉 Peor:{C.RESET}   W{worst_w.world_id:>02}  {C.DIM}│{C.RESET}  age={fmt_time(worst_w.local_best_age)}  agents={worst_w.agent_count:<6} {C.CYAN}║{C.RESET}
  {C.CYAN}║{C.RESET}                                                            {C.CYAN}║{C.RESET}
  {C.CYAN}╚════════════════════════════════════════════════════════════╝{C.RESET}

  {C.DIM}  Ctrl+C para guardar y salir{C.RESET}
""")


def main():
    args = parse_args()
    num_worlds = args["num_worlds"]
    save_interval = args["save_interval"]

    storage = Storage()
    storage.load()

    loaded_brain = storage.load_brain()
    trainer = Trainer(shared_brain=loaded_brain)

    clear_screen()
    print(f"""
{C.CYAN}{C.BOLD}
    ╔═══════════════════════════════════════════════════════╗
    ║  🧬  TURBO v3 — SHARED LEARNING (100% útil)         ║
    ╚═══════════════════════════════════════════════════════╝{C.RESET}

    {C.DIM}Mundos:{C.RESET}  {C.BOLD}{num_worlds}{C.RESET}
    {C.DIM}Récord:{C.RESET}  {C.YELLOW}{fmt_time(storage.best_age)}{C.RESET}
    {C.GREEN}▶ Cada muerte mejora el cerebro global{C.RESET}
""")
    time.sleep(1)

    last_record_step = 0
    step_count = 0

    def on_world_reset(world: World):
        nonlocal last_record_step
        was_new = storage.update_best_age(world.local_best_age)
        if was_new:
            last_record_step = step_count
            storage.save_brain(trainer.shared_brain)
        storage.increment_resets()

    worlds = [
        World(world_id=i, trainer=trainer, on_reset=on_world_reset)
        for i in range(num_worlds)
    ]

    record_history: list[int] = [storage.best_age]
    agents_history: list[int] = []

    start_time = time.time()
    last_save_time = start_time
    last_display_time = start_time
    sps = 0.0
    last_step_time = start_time
    last_step_count = 0

    clear_screen()

    try:
        while True:
            for world in worlds:
                world.update(trainer)

            step_count += 1
            now = time.time()

            if now - last_step_time >= 1.0:
                sps = (step_count - last_step_count) / (now - last_step_time)
                last_step_count = step_count
                last_step_time = now

                record_history.append(storage.best_age)
                if len(record_history) > 200:
                    record_history = record_history[-200:]

                total_agents = sum(w.agent_count for w in worlds)
                agents_history.append(total_agents)
                if len(agents_history) > 200:
                    agents_history = agents_history[-200:]

            if now - last_display_time >= 0.5:
                print_dashboard(
                    step_count, now - start_time, storage, trainer, worlds,
                    sps, record_history, agents_history,
                    last_record_step, step_count,
                )
                last_display_time = now

            if now - last_save_time >= save_interval:
                elapsed_ms = int((now - start_time) * 1000)
                for world in worlds:
                    storage.update_best_age(world.local_best_age)
                storage.save(brain=trainer.shared_brain, elapsed_ms=elapsed_ms)
                last_save_time = now

    except KeyboardInterrupt:
        pass

    final_elapsed = int((time.time() - start_time) * 1000)
    for world in worlds:
        storage.update_best_age(world.local_best_age)
    storage.save(brain=trainer.shared_brain, elapsed_ms=final_elapsed)

    clear_screen()
    print(f"""
{C.CYAN}{C.BOLD}
    ╔═══════════════════════════════════════════════════════╗
    ║       🧬  SESIÓN TURBO v3 FINALIZADA  🧬            ║
    ╚═══════════════════════════════════════════════════════╝{C.RESET}

    {C.BOLD}⏱  Duración:{C.RESET}       {fmt_time(final_elapsed)}
    {C.BOLD}📊 Steps:{C.RESET}          {fmt_num(step_count)}
    {C.BOLD}⚡ Velocidad:{C.RESET}      {sps:.0f} steps/s

    {C.YELLOW}{C.BOLD}🏆 Récord:{C.RESET}         {C.YELLOW}{fmt_time(storage.best_age)}{C.RESET}
    {C.BOLD}🧠 Updates:{C.RESET}        {fmt_num(trainer.total_updates)} {C.GREEN}(100% útiles){C.RESET}
    {C.BOLD}🔄 Resets:{C.RESET}         {fmt_num(storage.resets_count)}

    {C.GREEN}✓ Guardado en data/{C.RESET}
""")


if __name__ == "__main__":
    main()
