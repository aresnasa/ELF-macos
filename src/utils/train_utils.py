"""Training-time utilities: train state, optimizer/schedule helpers.

Extracted from train.py for reuse and readability.
"""

import queue
import threading
from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax.training import train_state

from utils.logging_utils import log_for_0

PRNGKey = jax.random.PRNGKey


# ============================================
# Train State with EMA
# ============================================
class TrainState(train_state.TrainState):
    dropout_rng: PRNGKey
    ema_params1: Any = None
    epoch: int = 0


def prefetch_to_device(iterator, size=2):
    """Prefetch batches to device asynchronously."""
    q = queue.Queue(maxsize=size)

    def enqueue():
        for item in iterator:
            q.put(item)
        q.put(None)

    threading.Thread(target=enqueue, daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            break
        yield item


# ============================================
# Muon Optimizer (standalone for jax-metal compat)
# ============================================
def _newton_schulz(M, steps=5):
    """Newton-Schulz iteration for matrix orthogonalization."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = M / (jnp.linalg.norm(M, axis=(-2, -1), keepdims=True) + 1e-7)
    MT = jnp.swapaxes(M, -1, -2)
    for _ in range(steps):
        A = X @ jnp.swapaxes(X, -1, -2)
        B = a * A + b * (A @ A) + c * (A @ A @ A)
        X = B @ X
    return X


def _muon(learning_rate, momentum=0.95, nesterov=True, ns_steps=5):
    """Muon: Momentum + Newton-Schulz orthogonalization.

    Compatible with optax 0.2.4 / jax-metal. Applies Newton-Schulz to
    2D+ parameters (weight matrices); falls back to Adam for 1D params
    (biases, norms, scalars).
    """
    def init_fn(params):
        momentum_buf = jax.tree.map(jnp.zeros_like, params)
        adam_m = jax.tree.map(jnp.zeros_like, params)
        adam_v = jax.tree.map(jnp.zeros_like, params)
        step = jnp.zeros([], jnp.int32)
        return (momentum_buf, adam_m, adam_v, step)

    def update_fn(updates, state, params=None):
        momentum_buf, adam_m, adam_v, step = state
        lr = learning_rate(step) if callable(learning_rate) else learning_rate

        def _update_1d(g, m_buf, a_m, a_v):
            new_m = 0.9 * a_m + 0.1 * g
            new_v = 0.999 * a_v + 0.001 * g ** 2
            m_hat = new_m / (1 - 0.9 ** (step + 1))
            v_hat = new_v / (1 - 0.999 ** (step + 1))
            u = lr * m_hat / (jnp.sqrt(v_hat) + 1e-8)
            return u, m_buf, new_m, new_v

        def _update_nd(g, m_buf, a_m, a_v):
            new_buf = momentum * m_buf + g
            if nesterov:
                effective = g + momentum * new_buf
            else:
                effective = new_buf
            orig_shape = effective.shape
            mat = effective.reshape(orig_shape[0], -1) if effective.ndim > 2 else effective
            ortho = _newton_schulz(mat, steps=ns_steps)
            ortho = ortho.reshape(orig_shape) if len(orig_shape) > 2 else ortho
            norm_g = jnp.linalg.norm(g)
            norm_o = jnp.linalg.norm(ortho)
            u = lr * 0.02 * ortho * (norm_g / (norm_o + 1e-7))
            return u, new_buf, a_m, a_v

        def _update_per_leaf(g, m_buf, a_m, a_v):
            if g.ndim <= 1:
                return _update_1d(g, m_buf, a_m, a_v)
            return _update_nd(g, m_buf, a_m, a_v)

        results = jax.tree.map(
            _update_per_leaf, updates, momentum_buf, adam_m, adam_v,
        )
        # results is a pytree where each leaf is (update, new_m_buf, new_adam_m, new_adam_v)
        treedef = jax.tree.structure(updates)
        leaves = jax.tree.leaves(results)
        n = len(leaves)
        updates_out = treedef.unflatten(leaves[0::4])
        new_momentum_buf = treedef.unflatten(leaves[1::4])
        new_adam_m = treedef.unflatten(leaves[2::4])
        new_adam_v = treedef.unflatten(leaves[3::4])
        return updates_out, (new_momentum_buf, new_adam_m, new_adam_v, step + 1)

    return optax.GradientTransformation(init_fn, update_fn)


# ============================================
# Optimizer
# ============================================
def get_optimizer(config, lr_schedule, grad_accum_steps: int = 1):
    """Build optax chain (gradient clipping + AdamW/Muon).

    grad_accum_steps > 1 wraps the inner optimizer in optax.MultiSteps so optimizer
    state only updates every K mini-batches.
    """
    if config.optimizer == "muon":
        inner = _muon(learning_rate=lr_schedule)
    elif config.optimizer == "adamw":
        inner = optax.adamw(
            learning_rate=lr_schedule, weight_decay=config.weight_decay,
            b1=config.adam_b1, b2=config.adam_b2,
        )
    else:
        raise ValueError(f"Unknown optimizer: {config.optimizer}. Choose 'adamw' or 'muon'.")

    log_for_0(f"Using {'Muon' if config.optimizer == 'muon' else 'AdamW'} optimizer")
    if grad_accum_steps > 1:
        inner = optax.MultiSteps(inner, every_k_schedule=grad_accum_steps)
    return optax.chain(optax.clip_by_global_norm(1.0), inner)


# ============================================
# Learning Rate Schedule
# ============================================
def create_learning_rate_fn(
    num_train_steps: int,
    num_warmup_steps: int,
    learning_rate: float,
    schedule: str = "constant",
    min_lr: float = 0.0,
):
    """Create learning rate schedule with linear warmup."""
    warmup_fn = optax.linear_schedule(
        init_value=0.0, end_value=learning_rate, transition_steps=num_warmup_steps,
    )
    if schedule == "cosine":
        decay_fn = optax.cosine_decay_schedule(
            init_value=learning_rate,
            decay_steps=num_train_steps - num_warmup_steps,
            alpha=min_lr / learning_rate if learning_rate > 0 else 0.0,
        )
    else:
        decay_fn = optax.constant_schedule(learning_rate)
    return optax.join_schedules(schedules=[warmup_fn, decay_fn], boundaries=[num_warmup_steps])
