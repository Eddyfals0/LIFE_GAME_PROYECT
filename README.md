# 🧬 Life Game — Simulador de Agentes Inteligentes

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-CC0_1.0-green.svg)](LICENSE)
[![NumPy](https://img.shields.io/badge/NumPy-1.24+-orange.svg)](https://numpy.org)
[![Pygame](https://img.shields.io/badge/Pygame-2.5+-red.svg)](https://pygame.org)

Simulación multi-agente donde entidades inteligentes aprenden a sobrevivir mediante **aprendizaje reforzado (REINFORCE)** con redes neuronales. Los agentes deben encontrar comida y agua en mundos procedurales mientras compiten entre sí por recursos.

---

## 🚀 Inicio Rápido

### Requisitos

- Python 3.10+
- pip

### Instalación

```bash
git clone https://github.com/Eddyfals0/LIFE_GAME_PROYECT.git
cd LIFE_GAME_PROYECT
pip install -r requirements.txt
```

### Ejecutar

```bash
# Entrenamiento visual (16 mundos, interfaz gráfica)
python run_training.py

# 🚀 Entrenamiento TURBO (64 mundos, solo consola, máxima velocidad)
python run_turbo.py

# Turbo con más mundos
python run_turbo.py --worlds 128

# Simulación interactiva (un solo mundo)
python run_simulation.py
```

---

## 🎮 Modos de Ejecución

| Modo | Comando | Mundos | Velocidad | Uso |
|------|---------|--------|-----------|-----|
| **Visual** | `python run_training.py` | 16 | Normal | Observar el entrenamiento |
| **Turbo** | `python run_turbo.py` | 64 | Máxima | Entrenar en serio |
| **Simulación** | `python run_simulation.py` | 1 | Real-time | Explorar un mundo |

### Controles

| Tecla | Acción |
|-------|--------|
| `Click izquierdo` | Agregar agente (en simulación) |
| `Cerrar ventana` | Guardar progreso y salir |
| `Ctrl+C` | Guardar y salir (en turbo) |

---

## 📁 Estructura del Proyecto

```
LIFE_GAME_PROYECT/
├── run_training.py          # Entrenamiento multi-mundo
├── run_simulation.py        # Simulación interactiva
├── requirements.txt         # Dependencias
│
├── config/                  # Configuración centralizada
│   └── settings.py          # Constantes y parámetros
│
├── core/                    # Lógica de simulación
│   ├── agent.py             # Agente inteligente
│   ├── world.py             # Mundo simulado
│   └── resources.py         # Recursos (arbustos/lagos)
│
├── ai/                      # Inteligencia artificial
│   ├── brain.py             # Red neuronal (3 capas, ReLU, Softmax)
│   ├── memory.py            # Buffer de experiencia
│   └── trainer.py           # Algoritmo REINFORCE
│
├── rendering/               # Visualización
│   ├── renderer.py          # Motor de rendering (visual/headless)
│   ├── hud.py               # Panel de estadísticas
│   └── colors.py            # Paleta de colores
│
├── persistence/             # Guardado/carga de datos
│   └── storage.py           # Serialización de cerebros y stats
│
├── data/                    # Datos generados (no versionados)
│   ├── best_brain.npz       # Mejor red neuronal
│   └── stats.npz            # Estadísticas acumuladas
│
├── docs/                    # Documentación detallada
│   ├── PAPER.md             # Documento técnico-académico
│   ├── ARCHITECTURE.md      # Arquitectura del sistema
│   ├── NEURAL_NETWORK.md    # Detalles de la red neuronal
│   ├── REINFORCEMENT.md     # Algoritmo de entrenamiento
│   ├── AGENTS.md            # Funcionamiento de agentes
│   └── CONTRIBUTING.md      # Guía para contribuir
│
└── extras/                  # Scripts adicionales
    └── conway.py            # Game of Life (referencia)
```

---

## 🧠 Modelo Neuronal

| Capa | Dimensión | Activación |
|------|-----------|------------|
| Input | 29 | — |
| Hidden 1 | 64 | ReLU |
| Hidden 2 | 32 | ReLU |
| Hidden 3 | 16 | ReLU |
| Output | 6 | Softmax |

**Total parámetros:** ~4,064

El input incluye: visión local (5×5 = 25 celdas), hambre, sed, felicidad y miedo.

Las 6 acciones de salida son: quieto, arriba, abajo, izquierda, derecha, atacar.

---

## 📊 Entrenamiento

- **Algoritmo:** REINFORCE con baseline adaptativo
- **Descuento temporal:** γ = 0.99
- **Reward shaping:** +1 por sobrevivir, +5 por comer/beber, −10 por morir
- **Evolución:** Mutación gaussiana en reproducción (σ = 0.05)
- **Multi-mundo:** 16 mundos simultáneos para diversidad de experiencias

---

## 📖 Documentación

Para más detalles, consulta los documentos en [`docs/`](docs/):

- [**PAPER.md**](docs/PAPER.md) — Documento técnico-académico completo
- [**ARCHITECTURE.md**](docs/ARCHITECTURE.md) — Diagrama y explicación de la arquitectura
- [**NEURAL_NETWORK.md**](docs/NEURAL_NETWORK.md) — Detalles de la red neuronal
- [**REINFORCEMENT.md**](docs/REINFORCEMENT.md) — Algoritmo REINFORCE explicado
- [**AGENTS.md**](docs/AGENTS.md) — Ciclo de vida de los agentes
- [**CONTRIBUTING.md**](docs/CONTRIBUTING.md) — Cómo contribuir

---

## 📜 Licencia

Este proyecto está bajo la licencia [CC0 1.0 Universal](LICENSE) — dominio público.
