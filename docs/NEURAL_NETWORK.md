# Red Neuronal — Documentación Técnica

## Arquitectura

La red neuronal `EnhancedBrain` es un perceptrón multicapa (MLP) feedforward con 3 capas ocultas:

```
Input (29) ──→ [Dense + ReLU] (64) ──→ [Dense + ReLU] (32) ──→ [Dense + ReLU] (16) ──→ [Dense + Softmax] (6)
```

### Dimensiones

| Capa | Entrada | Salida | Parámetros (W + b) | Activación |
|------|---------|--------|--------------------|------------|
| 1 | 29 | 64 | 29×64 + 64 = 1,920 | ReLU |
| 2 | 64 | 32 | 64×32 + 32 = 2,080 | ReLU |
| 3 | 32 | 16 | 32×16 + 16 = 528 | ReLU |
| 4 (output) | 16 | 6 | 16×6 + 6 = 102 | Softmax |

**Total: 4,630 parámetros**

### Vector de Entrada (29 dimensiones)

| Posición | Contenido | Rango |
|----------|-----------|-------|
| 0–24 | Visión local (5×5 celdas) | [0, 1] normalizado |
| 25 | Hambre | [0, 1] |
| 26 | Sed | [0, 1] |
| 27 | Felicidad | [0, 1] |
| 28 | Miedo | [0, 1] |

### Codificación de la Visión

Cada celda en la ventana 5×5 se codifica como:

| Valor | Significado |
|-------|-------------|
| 0.0 | Vacío / Fuera del mapa |
| 0.33 | Arbusto (comida) |
| 0.67 | Lago (agua) |
| 1.0 | Otro agente |

### Vector de Salida (6 acciones)

| Índice | Acción | (dx, dy) |
|--------|--------|----------|
| 0 | Quedarse quieto | (0, 0) |
| 1 | Mover arriba | (0, −1) |
| 2 | Mover abajo | (0, +1) |
| 3 | Mover izquierda | (−1, 0) |
| 4 | Mover derecha | (+1, 0) |
| 5 | Atacar / Quieto | (0, 0) |

---

## Inicialización

### He Initialization (Kaiming)

Para capas con ReLU, usamos He initialization:

```
W ~ N(0, sqrt(2 / fan_in))
```

Esto previene el problema de vanishing/exploding gradients en redes profundas con ReLU.

### Bias

Todos los bias se inicializan en **0**.

---

## Forward Pass

```python
z1 = x @ W1 + b1       # Capa 1
h1 = max(0, z1)         # ReLU

z2 = h1 @ W2 + b2       # Capa 2
h2 = max(0, z2)         # ReLU

z3 = h2 @ W3 + b3       # Capa 3
h3 = max(0, z3)         # ReLU

logits = h3 @ W4 + b4   # Capa output
probs = softmax(logits)  # Normalización
```

### Softmax Numéricamente Estable

```python
logits_stable = logits - max(logits)  # Prevent overflow
exp_logits = exp(logits_stable)
probs = exp_logits / sum(exp_logits)
```

---

## Selección de Acción

La acción se **muestrea** de la distribución de probabilidad (no argmax), lo que permite exploración:

```python
action = random_choice(6, p=probs)
log_prob = log(probs[action])
```

---

## Evolución por Mutación

Cuando un agente se reproduce, su hijo hereda una copia del cerebro con **mutación gaussiana**:

```python
W += N(0, σ) × ones(shape)   # σ = 0.05
```

Esto permite exploración evolutiva además del gradient descent.

---

## Mejoras vs. Versión Anterior

| Aspecto | Antes (SimpleBrain) | Ahora (EnhancedBrain) |
|---------|--------------------|-----------------------|
| Capas ocultas | 1 | 3 |
| Activación | tanh | ReLU |
| Inicialización | Random ×0.1 | He initialization |
| Bias | No | Sí |
| Input | 31 (con ruido random) | 29 (solo señal útil) |
| Parámetros | ~1,184 | ~4,630 |
| Backprop | No (solo mutación) | Sí (policy gradient completo) |
| Softmax | Básica | Numéricamente estable |
