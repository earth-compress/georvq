"""Sample geometry: how one training sample is cut from the resident pool.

The loop sees only `draw(batch) -> (tensor, meta)`, where meta is a dict
of per-sample tensors (the store row when `return_rows` is set).
Validation does not draw through the sampler: it scores fixed tokens,
and a source with sampled prep makes it deterministic through
`_prep_deterministic`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import torch


class WindowSampler:
    """One random `window`-px crop per sample, all bands, drawn by
    ChipPool.sample_batch.

    With `prefetch`, one background thread draws the next batch with the
    arguments of the last call while the caller uses the current one. A
    call with other arguments discards that batch and draws in the
    caller's thread. Every draw then comes from the sampler's own
    generator, seeded with `seed`, in call order: a discarded batch
    gives its random state back, so the crops do not depend on thread
    timing, and `state()` restored by `set_state()` repeats the batch
    that was pending."""

    def __init__(self, pool, model_cfg, prefetch=False, seed=0):
        self.pool = pool
        self.cfg = model_cfg
        self.generator = None
        self._executor = None
        self._pending = None          # (arguments, future) of the next batch
        self._state_before_pending = None
        if prefetch:
            self.generator = torch.Generator(device=pool.pool_device)
            self.generator.manual_seed(seed)
            self._executor = ThreadPoolExecutor(
                1, thread_name_prefix="georvq-prefetch")

    def draw(self, batch, align=False, return_rows=False, generator=None):
        """(tensor [B, ...], meta dict of per-sample tensors)."""
        if self._executor is None:
            return self._sample(batch, align, return_rows, generator)
        if generator is not None:
            raise ValueError("a prefetching sampler draws from its own "
                             "generator")
        args = (batch, align, return_rows)
        if self._pending is not None and self._pending[0] == args:
            out = self._pending[1].result()
        else:
            self._discard_pending()
            out = self._sample(*args, self.generator)
        self._state_before_pending = self.generator.get_state()
        self._pending = (args, self._executor.submit(
            self._sample, *args, self.generator))
        return out

    def _sample(self, batch, align, return_rows, generator):
        out = self.pool.sample_batch(batch, self.cfg.window, align=align,
                                     return_rows=return_rows,
                                     generator=generator)
        if return_rows:
            crop, rows = out
            return crop, {"row": rows}
        return out, {}

    def _discard_pending(self):
        if self._pending is not None:
            self._pending[1].exception()      # waits without raising
            self.generator.set_state(self._state_before_pending)
            self._pending = None

    def state(self):
        """The generator state from which the next batch is drawn, as a
        CPU byte tensor, or None without prefetch."""
        if self.generator is None:
            return None
        if self._pending is not None:
            return self._state_before_pending
        return self.generator.get_state()

    def set_state(self, state):
        """Draw the next batch from `state`, as returned by `state()`."""
        self._discard_pending()
        self.generator.set_state(state.cpu())

    def close(self):
        """Wait for the pending draw and stop the background thread."""
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
