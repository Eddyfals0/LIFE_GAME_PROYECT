"""
Paleta de colores centralizada para el rendering.

Todos los colores del sistema se definen aquí para mantener
consistencia visual y facilitar cambios de tema.
Paleta premium con gradientes de color y efectos visuales.
"""

# ──────────────────────────────────────────────
# Fondos y bordes
# ──────────────────────────────────────────────
BLACK = (10, 10, 15)           # Negro ligeramente azulado
PANEL_BG = (18, 18, 25)       # Panel oscuro con tono azul
PANEL_ACCENT = (30, 30, 45)   # Acento del panel
BOUNDARY = (40, 45, 60)       # Bordes con tono azul sutil
GRID_COLOR = (25, 28, 35)     # Cuadrícula muy sutil

# ──────────────────────────────────────────────
# Recursos — colores vibrantes
# ──────────────────────────────────────────────
BUSH_COLOR = (34, 197, 94)     # Verde esmeralda
BUSH_GLOW = (22, 163, 74)     # Verde más oscuro para borde
LAKE_COLOR = (56, 189, 248)    # Azul cielo brillante
LAKE_GLOW = (14, 165, 233)    # Azul más profundo

# ──────────────────────────────────────────────
# Etapas de vida de los agentes — paleta cuidada
# ──────────────────────────────────────────────
STAGE_COLORS = {
    "child": (248, 250, 252),  # Blanco brillante
    "adult": (239, 68, 68),    # Rojo coral
    "elder": (148, 163, 184),  # Gris azulado
    "dead":  (71, 85, 105),    # Gris oscuro
}

# Colores de contorno para agentes (más oscuros)
STAGE_OUTLINE = {
    "child": (203, 213, 225),
    "adult": (185, 28, 28),
    "elder": (100, 116, 139),
}

# ──────────────────────────────────────────────
# Texto del HUD — paleta moderna
# ──────────────────────────────────────────────
TEXT_COLOR = (226, 232, 240)    # Blanco cálido
TEXT_HIGHLIGHT = (52, 211, 153) # Verde menta brillante
TEXT_WARNING = (251, 191, 36)   # Amarillo ámbar
TEXT_RECORD = (250, 204, 21)    # Oro
TEXT_DIM = (100, 116, 139)      # Gris tenue
TEXT_BLUE = (96, 165, 250)      # Azul informativo
TEXT_MAGENTA = (192, 132, 252)  # Púrpura
TEXT_RED = (248, 113, 113)      # Rojo suave

# ──────────────────────────────────────────────
# Barras de progreso
# ──────────────────────────────────────────────
BAR_BG = (30, 30, 40)
BAR_GREEN = (34, 197, 94)
BAR_YELLOW = (251, 191, 36)
BAR_RED = (239, 68, 68)
