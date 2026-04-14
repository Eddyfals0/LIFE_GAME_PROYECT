"""
Red neuronal mejorada para los agentes.

Arquitectura de 3 capas ocultas con ReLU, softmax estable,
soporte para REINFORCE con entropy bonus y gradient clipping.
"""

from __future__ import annotations

import numpy as np

from config.settings import BRAIN


class EnhancedBrain:
    """
    Red neuronal feedforward de 3 capas ocultas.

    Arquitectura:
        Input(37) → Dense(64, ReLU) → Dense(32, ReLU) → Dense(16, ReLU) → Dense(6, Softmax)

    Mejoras sobre la versión anterior:
        - Entropy bonus para mantener exploración
        - Gradient clipping para estabilidad
        - Cache optimizado (sin almacenar pre-activaciones redundantes)

    Attributes:
        W1, W2, W3, W4: Matrices de pesos.
        b1, b2, b3, b4: Vectores de sesgo (bias).
        lr: Learning rate para REINFORCE.
    """

    def __init__(self, cfg: object = BRAIN):
        self._cfg = cfg

        # He initialization (sqrt(2/fan_in)) para ReLU
        self.W1 = np.random.randn(cfg.input_size, cfg.hidden1_size) * np.sqrt(2.0 / cfg.input_size)
        self.b1 = np.zeros(cfg.hidden1_size)

        self.W2 = np.random.randn(cfg.hidden1_size, cfg.hidden2_size) * np.sqrt(2.0 / cfg.hidden1_size)
        self.b2 = np.zeros(cfg.hidden2_size)

        self.W3 = np.random.randn(cfg.hidden2_size, cfg.hidden3_size) * np.sqrt(2.0 / cfg.hidden2_size)
        self.b3 = np.zeros(cfg.hidden3_size)

        self.W4 = np.random.randn(cfg.hidden3_size, cfg.output_size) * 0.1
        self.b4 = np.zeros(cfg.output_size)

        self.lr = cfg.learning_rate

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, dict]:
        """
        Forward pass completo.

        Args:
            x: Vector de entrada de dimensión (input_size,).

        Returns:
            (probs, cache) donde probs son probabilidades por acción
            y cache contiene activaciones intermedias para backprop.
            Cache optimizado: solo guarda h (post-ReLU), no z (pre-ReLU).
        """
        # Capa 1
        z1 = x @ self.W1 + self.b1
        h1 = np.maximum(0, z1)  # ReLU

        # Capa 2
        z2 = h1 @ self.W2 + self.b2
        h2 = np.maximum(0, z2)  # ReLU

        # Capa 3
        z3 = h2 @ self.W3 + self.b3
        h3 = np.maximum(0, z3)  # ReLU

        # Output: softmax estable
        logits = h3 @ self.W4 + self.b4
        logits_stable = logits - np.max(logits)
        exp_logits = np.exp(logits_stable)
        probs = exp_logits / (exp_logits.sum() + 1e-8)

        # Cache optimizado: h == 0 equivale a z <= 0 para ReLU
        cache = {
            "x": x, "h1": h1, "h2": h2, "h3": h3, "probs": probs,
        }
        return probs, cache

    def select_action(self, x: np.ndarray) -> tuple[int, float, dict]:
        """
        Selecciona una acción muestreando de la distribución de probabilidad.

        Returns:
            (action, log_prob, cache)
        """
        probs, cache = self.forward(x)
        action = np.random.choice(len(probs), p=probs)
        log_prob = np.log(probs[action] + 1e-8)
        return int(action), float(log_prob), cache

    def policy_gradient_update(
        self,
        saved_caches: list[dict],
        saved_actions: list[int],
        returns: np.ndarray,
    ) -> None:
        """
        Actualiza los pesos usando REINFORCE con entropy bonus y gradient clipping.

        ∇J ≈ Σ_t [ G_t · ∇ log π(a_t|s_t) + β · ∇ H(π) ]

        Args:
            saved_caches: Caches del forward pass en cada step.
            saved_actions: Acciones tomadas en cada step.
            returns: Returns con descuento (ya ajustados por baseline).
        """
        entropy_coeff = self._cfg.entropy_coeff
        max_grad_norm = self._cfg.max_grad_norm

        # Acumular gradientes
        dW1 = np.zeros_like(self.W1)
        db1 = np.zeros_like(self.b1)
        dW2 = np.zeros_like(self.W2)
        db2 = np.zeros_like(self.b2)
        dW3 = np.zeros_like(self.W3)
        db3 = np.zeros_like(self.b3)
        dW4 = np.zeros_like(self.W4)
        db4 = np.zeros_like(self.b4)

        for t in range(len(saved_actions)):
            cache = saved_caches[t]
            action = saved_actions[t]
            G = returns[t]

            probs = cache["probs"]
            h3 = cache["h3"]
            h2 = cache["h2"]
            h1 = cache["h1"]
            x = cache["x"]

            # ── Gradiente de policy: ∇ log π(a|s) ──
            d_logits = -probs.copy()
            d_logits[action] += 1.0  # ∇ log π(a|s) = (1_a - π)
            d_logits *= G  # Escalar por return

            # ── Entropy bonus: ∇ H(π) = -∇ Σ π log π ──
            # ∇H respecto a logits = π · (log π + 1) (negado para maximizar entropía)
            log_probs = np.log(probs + 1e-8)
            d_entropy = -probs * (log_probs + 1.0)
            d_logits += entropy_coeff * d_entropy

            # ── Backprop ──

            # Capa 4 (output)
            dW4 += np.outer(h3, d_logits)
            db4 += d_logits

            # Backprop a capa 3 (ReLU mask: h == 0 → gradiente = 0)
            dh3 = d_logits @ self.W4.T
            dh3[h3 <= 0] = 0  # ReLU derivative reconstruida desde h
            dW3 += np.outer(h2, dh3)
            db3 += dh3

            # Backprop a capa 2
            dh2 = dh3 @ self.W3.T
            dh2[h2 <= 0] = 0
            dW2 += np.outer(h1, dh2)
            db2 += dh2

            # Backprop a capa 1
            dh1 = dh2 @ self.W2.T
            dh1[h1 <= 0] = 0
            dW1 += np.outer(x, dh1)
            db1 += dh1

        # Normalizar por número de steps
        n = max(len(saved_actions), 1)
        grads = [dW1/n, db1/n, dW2/n, db2/n, dW3/n, db3/n, dW4/n, db4/n]

        # ── Gradient clipping por norma global ──
        total_norm = np.sqrt(sum(np.sum(g**2) for g in grads))
        if total_norm > max_grad_norm:
            scale = max_grad_norm / (total_norm + 1e-8)
            grads = [g * scale for g in grads]

        # Aplicar gradientes
        self.W1 += self.lr * grads[0]
        self.b1 += self.lr * grads[1]
        self.W2 += self.lr * grads[2]
        self.b2 += self.lr * grads[3]
        self.W3 += self.lr * grads[4]
        self.b3 += self.lr * grads[5]
        self.W4 += self.lr * grads[6]
        self.b4 += self.lr * grads[7]

    def mutate(self, sigma: float | None = None) -> None:
        """Aplica mutación gaussiana a todos los pesos (para evolución)."""
        s = sigma or self._cfg.mutation_sigma
        self.W1 += np.random.randn(*self.W1.shape) * s
        self.W2 += np.random.randn(*self.W2.shape) * s
        self.W3 += np.random.randn(*self.W3.shape) * s
        self.W4 += np.random.randn(*self.W4.shape) * s
        self.b1 += np.random.randn(*self.b1.shape) * s
        self.b2 += np.random.randn(*self.b2.shape) * s
        self.b3 += np.random.randn(*self.b3.shape) * s
        self.b4 += np.random.randn(*self.b4.shape) * s

    def copy(self) -> EnhancedBrain:
        """Retorna una copia profunda del cerebro."""
        new = EnhancedBrain.__new__(EnhancedBrain)
        new._cfg = self._cfg
        new.W1 = self.W1.copy()
        new.b1 = self.b1.copy()
        new.W2 = self.W2.copy()
        new.b2 = self.b2.copy()
        new.W3 = self.W3.copy()
        new.b3 = self.b3.copy()
        new.W4 = self.W4.copy()
        new.b4 = self.b4.copy()
        new.lr = self.lr
        return new

    def get_params(self) -> dict[str, np.ndarray]:
        """Retorna todos los parámetros como diccionario (para serialización)."""
        return {
            "W1": self.W1, "b1": self.b1,
            "W2": self.W2, "b2": self.b2,
            "W3": self.W3, "b3": self.b3,
            "W4": self.W4, "b4": self.b4,
        }

    def set_params(self, params: dict[str, np.ndarray]) -> None:
        """Carga parámetros desde un diccionario."""
        self.W1 = params["W1"]
        self.b1 = params["b1"]
        self.W2 = params["W2"]
        self.b2 = params["b2"]
        self.W3 = params["W3"]
        self.b3 = params["b3"]
        self.W4 = params["W4"]
        self.b4 = params["b4"]

    @property
    def param_count(self) -> int:
        """Número total de parámetros entrenables."""
        return sum(p.size for p in self.get_params().values())
