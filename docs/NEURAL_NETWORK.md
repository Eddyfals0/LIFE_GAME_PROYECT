# Red Neuronal — Documentación Técnica (v2)

## Arquitectura

La red neuronal `EnhancedBrain` es un perceptrón multicapa (MLP) feedforward con 3 capas ocultas:

```
Input (37) ──→ [Dense + ReLU] (64) ──→ [Dense + ReLU] (32) ──→ [Dense + ReLU] (16) ──→ [Dense + Softmax] (6)
```

### Dimensiones

| Capa | Entrada | Salida | Parámetros (W + b) | Activación |
|------|---------|--------|--------------------|------------|
| 1 | 37 | 64 | 37×64 + 64 = 2,432 | ReLU |
| 2 | 64 | 32 | 64×32 + 32 = 2,080 | ReLU |
| 3 | 32 | 16 | 32×16 + 16 = 528 | ReLU |
| 4 (output) | 16 | 6 | 16×6 + 6 = 102 | Softmax |

**Total: 5,142 parámetros**

---

## Vector de Entrada (37 dimensiones)

| Posición | Contenido | Rango | Propósito |
|----------|-----------|-------|-----------|
| 0–24 | Visión local (5×5 celdas) | [0, 1] | Percepción espacial |
| 25 | Hambre | [0, 1] | Estado fisiológico |
| 26 | Sed | [0, 1] | Estado fisiológico |
| 27 | Felicidad | [0, 1] | Señal emocional |
| 28 | Miedo | [0, 1] | Señal de urgencia |
| 29–34 | Última acción (one-hot) | {0, 1} | Memoria temporal |
| 35 | Δ Hambre (cambio) | [−1, 1] | Tendencia |
| 36 | Δ Sed (cambio) | [−1, 1] | Tendencia |

### Codificación de la Visión

| Valor | Significado |
|-------|-------------|
| 0.0 | Vacío / Fuera del mapa |
| 0.33 | Arbusto (comida) |
| 0.67 | Lago (agua) |
| 1.0 | Otro agente |

---

## Mejoras v2

### 1. Entropy Bonus (Exploración)

Se agrega un término de entropía al gradiente de política:

```
∇J = Σ_t [ G_t · ∇ log π(a_t|s_t) + β · ∇ H(π) ]
```

Donde H(π) = −Σ π(a) · log π(a). El coeficiente β = 0.01 incentiva a la red a mantener incertidumbre entre acciones, evitando el colapso a una política determinista.

**Sin entropy bonus:** El agente aprende a siempre ir a la derecha → se queda atrapado.
**Con entropy bonus:** El agente mantiene exploración → descubre mejores estrategias.

### 2. Gradient Clipping

Los gradientes se limitan por norma global:

```python
total_norm = sqrt(Σ ||grad||²)
if total_norm > max_grad_norm:  # max = 1.0
    grads *= max_grad_norm / total_norm
```

Esto previene actualizaciones destructivas cuando un episodio produce returns extremos.

### 3. Memoria Temporal

El agente ahora sabe "de dónde viene":
- **Última acción** (one-hot de 6 dims): permite secuencias como "fui a la derecha, ahora sigo derecha"
- **Δ Hambre y Δ Sed**: la red puede detectar "mi hambre está bajando rápido" vs "acabo de comer"

### 4. Cache Optimizado

Se eliminó el almacenamiento de pre-activaciones (z1, z2, z3). La máscara ReLU se reconstruye desde h (h == 0 ↔ z ≤ 0), reduciendo el uso de memoria por step en ~40%.

### 5. Proximity Reward

El trainer ahora recompensa **acercarse** al recurso necesario:
- Si hambre < 50 y hay arbusto a distancia d: reward += 0.5 × (1 − d/10)
- Si sed < 50 y hay lago a distancia d: reward += 0.5 × (1 − d/10)

Esto crea un gradiente suave que guía al agente hacia los recursos.

### 6. Percepción O(1)

La detección de otros agentes usa un `set` pre-calculado (`occupancy map`) en vez de iterar sobre todos los agentes. Reducción de O(N²) a O(N).

---

## Comparación de Versiones

| Aspecto | v1 | v2 |
|---------|----|----|
| Input size | 29 | **37** |
| Parámetros | 4,630 | **5,142** |
| Entropy bonus | No | **Sí (β=0.01)** |
| Gradient clipping | No | **Sí (norm=1.0)** |
| Memoria temporal | No | **Última acción + Δstats** |
| Proximity reward | No | **Sí (radio=10)** |
| Percepción agentes | O(N²) | **O(1) occupancy** |
| Cache size/step | ~300 floats | **~180 floats** |
| Normalización returns | Doble | **Baseline + std** |
| Low stat penalty | No | **Sí (< 20 → −0.5)** |

---

## Hiperparámetros

| Parámetro | Valor | Archivo |
|-----------|-------|---------|
| `learning_rate` | 0.001 | `config/settings.py` |
| `mutation_sigma` | 0.05 | `config/settings.py` |
| `entropy_coeff` | 0.01 | `config/settings.py` |
| `max_grad_norm` | 1.0 | `config/settings.py` |
| `gamma` | 0.99 | `config/settings.py` |
| `reward_alive` | +1.0 | `config/settings.py` |
| `reward_eat` | +5.0 | `config/settings.py` |
| `reward_drink` | +5.0 | `config/settings.py` |
| `reward_death` | −10.0 | `config/settings.py` |
| `reward_proximity` | +0.5 | `config/settings.py` |
| `reward_low_stat` | −0.5 | `config/settings.py` |
