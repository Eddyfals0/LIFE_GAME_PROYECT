# Algoritmo REINFORCE — Documentación Técnica

## Resumen

**REINFORCE** es un algoritmo de *policy gradient* que optimiza directamente la política del agente (la red neuronal) para maximizar la recompensa acumulada esperada.

A diferencia de métodos basados en valor (como Q-learning), REINFORCE trabaja directamente con probabilidades de acción.

---

## Flujo del Algoritmo

```mermaid
flowchart TD
    A[Agente percibe estado s_t] --> B[Red neuronal calcula π a_t|s_t]
    B --> C[Muestrear acción a_t ~ π]
    C --> D[Ejecutar acción en el mundo]
    D --> E[Recibir recompensa r_t]
    E --> F[Guardar: log π, r_t, cache]
    F --> G{¿Agente murió?}
    G -->|No| A
    G -->|Sí| H[Calcular returns G_t con descuento]
    H --> I[Restar baseline]
    I --> J[Actualizar pesos: ∇J ≈ Σ G_t · ∇ log π]
```

---

## Función de Recompensa (Reward Shaping)

| Evento | Recompensa | Propósito |
|--------|-----------|-----------|
| Sobrevivir 1 step | +1.0 | Incentivar supervivencia |
| Comer un arbusto | +5.0 | Recompensar búsqueda de comida |
| Beber de un lago | +5.0 | Recompensar búsqueda de agua |
| Morir | −10.0 | Penalizar comportamiento suicida |

---

## Returns con Descuento Temporal

Para cada step `t`, el return `G_t` se calcula como:

```
G_t = r_t + γ · r_{t+1} + γ² · r_{t+2} + ... + γ^(T-t) · r_T
```

Donde **γ = 0.99** es el factor de descuento.

### ¿Por qué descuento?

- Sin descuento (γ=1), todas las recompensas futuras pesan igual → el agente no distingue acciones inmediatas de lejanas.
- Con γ=0.99, una recompensa 100 pasos en el futuro vale solo 0.99^100 ≈ 0.37 de su valor original.
- Esto estabiliza el entrenamiento y le da prioridad a las decisiones inmediatas.

### Normalización

Los returns se normalizan (media=0, std=1):

```python
returns = (returns - mean(returns)) / std(returns)
```

Esto evita que magnitudes absolutas dominen los gradientes.

---

## Baseline Adaptativo

El **baseline** es un promedio móvil exponencial de los returns:

```python
baseline = (1 - α) · baseline + α · mean(returns)
# α = 0.01
```

Luego se restan del return:

```python
adjusted_returns = returns - baseline
```

### ¿Por qué un baseline?

Sin baseline, REINFORCE tiene **alta varianza**: pequeñas diferencias en recompensas producen actualizaciones ruidosas. El baseline centra los returns alrededor de cero, reduciendo la varianza sin introducir sesgo.

---

## Actualización de Pesos (Policy Gradient)

La regla de actualización es:

```
θ ← θ + lr · Σ_t [ G_t · ∇_θ log π(a_t | s_t) ]
```

En la práctica, para la capa de softmax:

```python
∇ log π(a | s) = e_a - π(s)
```

Donde `e_a` es el vector one-hot de la acción tomada.

Este gradiente se propaga hacia atrás por las 3 capas ocultas usando backpropagation estándar.

---

## Evolución + Gradient Descent

Este sistema usa un **enfoque híbrido**:

1. **Gradient descent (REINFORCE):** Actualiza los pesos del cerebro al morir el agente, basándose en su trayectoria.
2. **Mutación evolutiva:** Al reproducirse, el hijo hereda el cerebro con ruido gaussiano (σ=0.05).

|  | REINFORCE | Mutación |
|--|-----------|----------|
| **Cuándo** | Al morir un agente | Al reproducirse |
| **Alcance** | Ajuste fino de pesos | Exploración de nuevos espacios |
| **Velocidad** | Gradual y dirigido | Aleatorio |
| **Analogía** | Aprendizaje individual | Evolución genética |

---

## Hiperparámetros

| Parámetro | Valor | Descripción |
|-----------|-------|-------------|
| `gamma` | 0.99 | Factor de descuento temporal |
| `learning_rate` | 0.001 | Tasa de aprendizaje de la red |
| `mutation_sigma` | 0.05 | Desviación estándar de la mutación |
| `baseline_alpha` | 0.01 | Tasa de actualización del baseline |
| `reward_alive` | +1.0 | Recompensa por step vivo |
| `reward_eat` | +5.0 | Recompensa por comer |
| `reward_drink` | +5.0 | Recompensa por beber |
| `reward_death` | −10.0 | Penalización por morir |
