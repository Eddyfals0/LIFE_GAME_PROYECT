"""
Sistema de cámara para el viewport del mundo.

Gestiona el offset de vista y movimiento con teclas WASD.
"""

from __future__ import annotations

import pygame


class Camera:
    """
    Controla el desplazamiento de la vista sobre el mapa.

    Attributes:
        offset_x: Desplazamiento horizontal en píxeles.
        offset_y: Desplazamiento vertical en píxeles.
        speed: Velocidad de movimiento por step.
    """

    def __init__(self, speed: int = 10):
        self.offset_x = 0
        self.offset_y = 0
        self.speed = speed

    def handle_input(self, keys: pygame.key.ScancodeWrapper) -> None:
        """Actualiza el offset según las teclas presionadas."""
        if keys[pygame.K_w]:
            self.offset_y += self.speed
        if keys[pygame.K_s]:
            self.offset_y -= self.speed
        if keys[pygame.K_a]:
            self.offset_x += self.speed
        if keys[pygame.K_d]:
            self.offset_x -= self.speed

    def world_to_screen(self, x: int, y: int, cell_size: int) -> tuple[int, int]:
        """Convierte coordenadas de mundo a coordenadas de pantalla."""
        return (
            x * cell_size + self.offset_x,
            y * cell_size + self.offset_y,
        )

    def reset(self) -> None:
        """Resetea la cámara al origen."""
        self.offset_x = 0
        self.offset_y = 0
