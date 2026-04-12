"""
Paleta de colores centralizada para el rendering.

Todos los colores del sistema se definen aquí para mantener
consistencia visual y facilitar cambios de tema.
"""

# ──────────────────────────────────────────────
# Fondos y bordes
# ──────────────────────────────────────────────
BLACK = (0, 0, 0)
PANEL_BG = (30, 30, 30)
BOUNDARY = (80, 80, 80)
GRID_COLOR = (40, 40, 40)

# ──────────────────────────────────────────────
# Recursos
# ──────────────────────────────────────────────
BUSH_COLOR = (0, 200, 0)       # Verde brillante
LAKE_COLOR = (0, 100, 255)     # Azul

# ──────────────────────────────────────────────
# Etapas de vida de los agentes
# ──────────────────────────────────────────────
STAGE_COLORS = {
    "child": (255, 255, 255),  # Blanco
    "adult": (255, 0, 0),      # Rojo
    "elder": (150, 150, 150),  # Gris
    "dead":  (100, 0, 0),      # Rojo oscuro
}

# ──────────────────────────────────────────────
# Texto del HUD
# ──────────────────────────────────────────────
TEXT_COLOR = (255, 255, 255)
TEXT_HIGHLIGHT = (0, 255, 100)
TEXT_WARNING = (255, 200, 0)
