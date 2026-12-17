"""`data.pool.prefetch`: the next training batch drawn on a background
thread, from a generator whose state the resume checkpoint carries."""
import os
import signal
import threading

import pytest
import torch

from georvq.config import load_config
from georvq.data.build import build_synthetic_store
from georvq.data.pool import ChipPool
from georvq.data.sampler import WindowSampler


def _prefetch_threads():
    return [t for t in threading.enumerate()
            if t.name.startswith("georvq-prefetch") and t.is_alive()]


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    d = tmp_path_factory.mktemp("store")
    build_synthetic_store(d / "s", n_chips=8, bands=8, chip_px=64,
                          shard_size=4)
    cfg = load_config("configs/smoke.yaml", [f"data.store_dir={d / 's'}"])
    from georvq.data.store import open_store
    store = open_store(str(d / "s"))
    rows, _ = store.split(val_frac=0.25)
    pool = ChipPool(store, rows, pool_size=8, device=torch.device("cpu"),
                    workers=0, seed=0)
    yield cfg, pool
    pool.shutdown()


def test_off_by_default_without_a_thread(rig):
    cfg, pool = rig
    assert cfg.data.pool.prefetch is False
    sampler = WindowSampler(pool, cfg.model)
    sampler.draw(4)
    assert sampler.state() is None and not _prefetch_threads()


def test_prefetched_draws_follow_the_generator_in_call_order(rig):
    """Each batch has the requested shape, and a call whose arguments
    differ from the pending batch's is drawn synchronously from the state
    that batch would have used, so the draws equal those of a sampler
    without prefetch on the same generator."""
    cfg, pool = rig
    window = cfg.model.window
    sampler = WindowSampler(pool, cfg.model, prefetch=True, seed=3)
    plain = WindowSampler(pool, cfg.model)
    generator = torch.Generator().manual_seed(3)
    try:
        for batch, rows in [(4, False), (4, False), (2, False), (2, True),
                            (4, False)]:
            got, meta = sampler.draw(batch, return_rows=rows)
            want, want_meta = plain.draw(batch, return_rows=rows,
                                         generator=generator)
            assert got.shape == (batch, cfg.model.bands, window, window)
            assert torch.equal(got, want)
            assert meta.keys() == want_meta.keys()
            if rows:
                assert torch.equal(meta["row"], want_meta["row"])
        assert len(_prefetch_threads()) == 1
    finally:
        sampler.close()
    assert not _prefetch_threads()


def test_restored_state_repeats_the_pending_batch(rig):
    cfg, pool = rig
    first = WindowSampler(pool, cfg.model, prefetch=True, seed=5)
    second = WindowSampler(pool, cfg.model, prefetch=True, seed=6)
    try:
        first.draw(4)
        state = first.state()
        want, _ = first.draw(4)
        second.set_state(state)
        got, _ = second.draw(4)
        assert torch.equal(got, want)
    finally:
        first.close()
        second.close()


@pytest.fixture
def smoke(tmp_path):
    build_synthetic_store(tmp_path / "store", n_chips=8, bands=8, chip_px=64,
                          shard_size=4)
    return [f"data.store_dir={tmp_path / 'store'}",
            f"log.out_dir={tmp_path / 'out'}", "data.pool.prefetch=true",
            "train.steps=6", "train.val_interval=6", "train.save_interval=6"]


def test_training_with_prefetch_ends_without_the_thread(smoke):
    from georvq.repro import load_checkpoint
    from georvq.train.loop import train
    run = train(load_config("configs/smoke.yaml", smoke), gpu=-1)
    assert os.path.exists(os.path.join(run, "final_val.json"))
    state = load_checkpoint(os.path.join(run, "model.pt"))["train_state"]
    assert state["sampler_rng"].dtype == torch.uint8
    assert not _prefetch_threads()


def test_a_run_stopped_by_sigusr1_ends_without_the_thread(smoke,
                                                        monkeypatch):
    from georvq.train import loop
    real = loop.mark_resets

    def mark(model, step, first_reset):
        if step == 3:
            os.kill(os.getpid(), signal.SIGUSR1)
        return real(model, step, first_reset)
    monkeypatch.setattr(loop, "mark_resets", mark)
    with pytest.raises(SystemExit) as e:
        loop.train(load_config("configs/smoke.yaml", smoke), gpu=-1)
    assert e.value.code == 0
    assert not _prefetch_threads()
