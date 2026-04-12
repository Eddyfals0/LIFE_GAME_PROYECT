# Guía de Contribución

¡Gracias por tu interés en contribuir a Life Game! 🎮

## Cómo Contribuir

### 1. Fork y Clone

```bash
git clone https://github.com/TU_USUARIO/LIFE_GAME_PROYECT.git
cd LIFE_GAME_PROYECT
pip install -r requirements.txt
```

### 2. Crea una Rama

```bash
git checkout -b feature/nombre-descriptivo
```

### 3. Estructura del Código

Sigue la estructura modular del proyecto:

| Directorio | Contenido |
|-----------|-----------|
| `config/` | Constantes y parámetros. Si agregas un nuevo parámetro, hazlo aquí. |
| `core/` | Lógica de simulación. Sin imports de `rendering/`. |
| `ai/` | Todo lo relacionado con redes neuronales y entrenamiento. |
| `rendering/` | Visualización. Solo imports de `config/` y tipos de `core/`. |
| `persistence/` | Guardado/carga de datos. |

### 4. Convenciones

- **Docstrings**: Todas las clases y funciones públicas deben tener docstring.
- **Type hints**: Usar type hints en parámetros y retornos.
- **Nombres en español**: Los comentarios y documentación van en español. Las variables y nombres de código van en inglés.
- **No estado global**: Evitar variables globales. Usar inyección de dependencias.

### 5. Prueba tu Cambio

Asegúrate de que los imports funcionen:

```bash
python -c "from config.settings import MAP; print('Config OK')"
python -c "from core.agent import Agent; print('Core OK')"
python -c "from ai.brain import EnhancedBrain; print('AI OK')"
```

Ejecuta ambos modos:

```bash
python run_training.py    # Modo visual
python run_simulation.py  # Simulación interactiva
```

### 6. Commit y PR

```bash
git add .
git commit -m "feat: descripción breve del cambio"
git push origin feature/nombre-descriptivo
```

Abre un Pull Request describiendo qué cambiaste y por qué.

---

## Ideas para Contribuir

- 🧪 Agregar tests unitarios para `ai/brain.py` y `core/agent.py`
- 📊 Dashboard de métricas (gráficas de evolución del best_age)
- 🌡️ Nuevos tipos de recursos (veneno, refugios, clima)
- 🧬 Implementar algoritmos alternativos (PPO, A2C)
- 🎨 Mejorar la interfaz gráfica (zoom, selección de agentes)
- 📝 Traducir documentación al inglés
