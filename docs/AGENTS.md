# Agentes — Documentación Técnica

## Ciclo de Vida

```mermaid
stateDiagram-v2
    [*] --> Niño: Nace (hereda cerebro)
    Niño --> Adulto: edad > 25% lifespan
    Adulto --> Anciano: edad > 75% lifespan
    Adulto --> Adulto: Reproduce (si hunger>70 & thirst>70)
    Anciano --> Muerto: edad > lifespan
    Niño --> Muerto: hambre=0 o sed=0
    Adulto --> Muerto: hambre=0 o sed=0
    Anciano --> Muerto: hambre=0 o sed=0
    Adulto --> Muerto: Pierde combate
    Muerto --> [*]: Entrena cerebro (REINFORCE)
```

### Etapas

| Etapa | Rango de Edad | Color | Puede Reproducirse | Puede Atacar |
|-------|--------------|-------|-------------------|-------------|
| Niño | 0% – 25% | Blanco | No | No |
| Adulto | 25% – 75% | Rojo | Sí | Sí |
| Anciano | 75% – 100% | Gris | No | Sí |

La duración de vida (`lifespan`) se asigna aleatoriamente entre 120s y 240s al nacer.

---

## Necesidades Internas

| Stat | Valor Inicial | Decaimiento | Restauración | Muerte si |
|------|--------------|-------------|--------------|-----------|
| Hambre | 100 | −0.5/step | +80 (arbusto) | ≤ 0 |
| Sed | 100 | −0.5/step | +80 (lago) | ≤ 0 |

### Emociones Derivadas

| Emoción | Fórmula | Rango | Propósito |
|---------|---------|-------|-----------|
| Felicidad | (hambre + sed) / 200 | [0, 1] | Input para la red |
| Miedo | 1 − felicidad | [0, 1] | Input para la red |

Las emociones no tienen efecto directo sobre el agente, pero la red neuronal puede aprender a usarlas como señal de urgencia (miedo alto → buscar recursos urgentemente).

---

## Percepción (Sensores)

### Visión Local

El agente ve una cuadrícula de **5×5 celdas** centrada en su posición (radio = 2):

```
[ ][ ][ ][ ][ ]
[ ][ ][ ][ ][ ]
[ ][ ][A][ ][ ]    A = Agente
[ ][ ][ ][ ][ ]
[ ][ ][ ][ ][ ]
```

Cada celda se codifica como un valor normalizado:

- `0.00` = Vacío
- `0.33` = Arbusto (comida)
- `0.67` = Lago (agua)
- `1.00` = Otro agente

### Vector de Observación Completo

```
[visión_0, visión_1, ..., visión_24, hambre, sed, felicidad, miedo]
```

Dimensión total: **29**

---

## Acciones

| Acción | Índice | Movimiento | Notas |
|--------|--------|------------|-------|
| Quieto | 0 | (0, 0) | No se mueve |
| Arriba | 1 | (0, −1) | |
| Abajo | 2 | (0, +1) | |
| Izquierda | 3 | (−1, 0) | |
| Derecha | 4 | (+1, 0) | |
| Atacar | 5 | (0, 0) | Solo adultos y ancianos |

### Combate

Cuando un agente adulto/anciano ejecuta la acción "Atacar" y hay otro agente en su misma celda:
- **50%** de probabilidad de matar al otro
- **50%** de probabilidad de morir

---

## Reproducción

Un agente adulto se reproduce automáticamente si:
- `hunger > 70`
- `thirst > 70`

Al reproducirse:
- Se crea un hijo en la misma posición
- El hijo hereda el cerebro con **mutación gaussiana** (σ = 0.05)
- El padre pierde **30 de hambre** y **30 de sed**

---

## Ciclo Step por Step

```
1. ¿Vivo? Si no → salir
2. ¿Vejez? Si edad > lifespan → morir
3. Percibir entorno → vector de 29 dimensiones
4. Red neuronal → distribución de probabilidad sobre 6 acciones
5. Muestrear acción
6. Ejecutar movimiento
7. ¿Arbusto? → comer (+80 hambre)
8. ¿Lago? → beber (+80 sed)
9. Decaimiento natural: hambre −0.5, sed −0.5
10. ¿Hambre ≤ 0 o sed ≤ 0? → morir
11. ¿Atacar? → combate (50/50)
12. Registrar experiencia (obs, acción, reward, log_prob)
13. Envejecer (+dt)
14. ¿Puede reproducirse? → crear hijo mutado
```
