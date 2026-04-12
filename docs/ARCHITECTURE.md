# Arquitectura del Sistema

## Diagrama General

```mermaid
graph TB
    subgraph "Puntos de Entrada"
        RT[run_training.py]
        RS[run_simulation.py]
    end

    subgraph "config/"
        CFG[settings.py<br/>Configuración centralizada]
    end

    subgraph "core/ — Dominio de Simulación"
        W[world.py<br/>Mundo simulado]
        A[agent.py<br/>Agente inteligente]
        R[resources.py<br/>Recursos: arbustos y lagos]
    end

    subgraph "ai/ — Inteligencia Artificial"
        B[brain.py<br/>Red neuronal 3 capas]
        M[memory.py<br/>Buffer de experiencia]
        T[trainer.py<br/>REINFORCE + baseline]
    end

    subgraph "rendering/ — Visualización"
        REN[renderer.py<br/>Motor de rendering]
        CAM[camera.py<br/>Sistema de cámara]
        HUD[hud.py<br/>Panel de stats]
        COL[colors.py<br/>Paleta de colores]
    end

    subgraph "persistence/ — Persistencia"
        S[storage.py<br/>Guardado/carga]
    end

    RT --> W
    RT --> T
    RT --> REN
    RT --> S
    RS --> W
    RS --> CAM
    RS --> S

    W --> A
    W --> R
    A --> B
    A --> M
    A --> T

    REN --> HUD
    REN --> COL

    CFG -.-> W
    CFG -.-> A
    CFG -.-> B
    CFG -.-> T
    CFG -.-> REN
    CFG -.-> S
```

## Flujo de Dependencias

Las dependencias fluyen en una sola dirección (de arriba a abajo):

```
Puntos de Entrada
    ↓
config/ (constantes y parámetros)
    ↓
core/ (lógica de simulación) ←→ ai/ (inteligencia artificial)
    ↓
rendering/ (visualización)
    ↓
persistence/ (guardado de datos)
```

**Regla clave:** `core/` y `ai/` nunca importan de `rendering/` ni de los puntos de entrada. Esto permite ejecutar en modo headless.

---

## Módulos

### `config/settings.py`

Centraliza **todas** las constantes del sistema usando `dataclass(frozen=True)`:

| Dataclass | Responsabilidad |
|-----------|----------------|
| `MapConfig` | Dimensiones del mapa, cantidad de recursos |
| `DisplayConfig` | Ventana, FPS, layout de mundos |
| `AgentConfig` | Comportamiento de agentes, umbrales de reproducción |
| `BrainConfig` | Hiperparámetros de la red neuronal |
| `TrainConfig` | Parámetros de REINFORCE (gamma, rewards, etc.) |

### `core/agent.py`

Clase `Agent` con ciclo completo de percepción-decisión-acción:
- Sensores: visión 5×5 + estados internos + emociones
- Acciones: moverse (4 direcciones), quieto, atacar
- Integración con `ExperienceBuffer` para REINFORCE

### `core/world.py`

Clase `World` que gestiona un entorno individual:
- Contiene agentes + recursos
- Auto-reinicio cuando todos los agentes mueren
- Callbacks para coordinar con el estado global

### `core/resources.py`

Clase `ResourceManager`:
- Arbustos (consumibles con regeneración)
- Lagos (permanentes)
- Búsquedas O(1) con `set`

### `ai/brain.py`

Clase `EnhancedBrain`:
- 3 capas ocultas con ReLU
- He initialization
- Softmax numéricamente estable
- Backprop completo para policy gradient
- Mutación para evolución

### `ai/memory.py`

Clase `ExperienceBuffer`:
- Almacena trayectorias (obs, action, reward, log_prob)
- Calcula returns con descuento temporal (γ)
- Normalización de returns

### `ai/trainer.py`

Clase `Trainer`:
- Reward shaping configurable
- Baseline adaptativo (media móvil exponencial)
- Actualización de redes con policy gradient

### `rendering/renderer.py`

Clase `Renderer`:
- Modo visual (Pygame) y headless
- Dibuja mundos, recursos, agentes
- Delegación a `HUD` para el panel lateral

### `persistence/storage.py`

Clase `Storage`:
- Serialización de cerebros (`.npz`)
- Tracking del mejor récord
- Estadísticas acumuladas entre sesiones

---

## Decisiones de Diseño

### ¿Por qué no Clean Architecture?

Seguimos el principio **YAGNI**: para un proyecto de simulación con ~20 archivos, Clean Architecture / Hexagonal introduciría complejidad innecesaria (interfaces abstractas, inyección de dependencias formal). Optamos por una **arquitectura modular por capas** que:

- Separa responsabilidades claramente
- Es fácil de entender y navegar
- Permite testear cada módulo independientemente
- Soporta modo headless sin cambios en el core

### ¿Por qué callbacks en `World`?

El `World` recibe `get_global_brain` y `on_reset` como callbacks en lugar de acceder a variables globales. Esto:

- Elimina estado global mutable
- Hace el mundo testeable en aislamiento
- Permite cambiar la estrategia de selección del mejor cerebro sin modificar `World`
