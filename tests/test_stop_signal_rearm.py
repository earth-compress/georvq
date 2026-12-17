"""Stop signals in compiled runs. On CUDA the compiler backend (libtriton)
installs native SIGUSR1 and SIGTERM handlers when it loads on a cold
compile cache, so the trainer's SIGUSR1 handler stops running although
`signal.getsignal` still reports it. That displacement needs CUDA; here it
is simulated on CPU by setting the native handlers to SIG_IGN through libc
after a compiled step."""
import ctypes
import os
import signal
import sys

import pytest

from georvq.config import load_config
from georvq.data.build import build_synthetic_store
from georvq.repro import load_checkpoint
from georvq.train.signals import STOP_SIGNALS, stop_on_signals

linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"),
                                reason="replaces native handlers through libc")


def _ignore_natively(signum):
    """SIG_IGN through libc, leaving Python's record of the handler as it
    was, as a native library that installs its own handler does."""
    libc = ctypes.CDLL(None)
    libc.signal.restype = ctypes.c_void_p
    libc.signal.argtypes = [ctypes.c_int, ctypes.c_void_p]
    libc.signal(int(signum), ctypes.c_void_p(1))


@linux_only
def test_rearm_restores_the_flag_handlers_after_a_native_displacement():
    with stop_on_signals() as stop:
        for s in STOP_SIGNALS:
            _ignore_natively(s)
        os.kill(os.getpid(), signal.SIGUSR1)
        assert not stop
        assert signal.getsignal(signal.SIGUSR1) == stop._handler
        stop.rearm()
        assert all(signal.getsignal(s) == stop._handler for s in STOP_SIGNALS)
        os.kill(os.getpid(), signal.SIGUSR1)
        assert stop and stop.signum == signal.SIGUSR1


def test_rearm_does_nothing_once_the_block_has_exited():
    before = {s: signal.getsignal(s) for s in STOP_SIGNALS}
    with stop_on_signals() as stop:
        pass
    stop.rearm()
    assert {s: signal.getsignal(s) for s in STOP_SIGNALS} == before


@linux_only
@pytest.mark.slow
def test_compiled_run_stops_on_sigusr1_after_a_native_displacement(
        tmp_path, monkeypatch):
    from georvq.train import loop
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    build_synthetic_store(tmp_path / "store", n_chips=8, bands=8, chip_px=64,
                          shard_size=4)
    real = loop.mark_resets

    def mark(model, step, first_reset):
        if step == 3:
            for s in STOP_SIGNALS:
                _ignore_natively(s)
        if step == 5:
            os.kill(os.getpid(), signal.SIGUSR1)
        return real(model, step, first_reset)
    monkeypatch.setattr(loop, "mark_resets", mark)
    cfg = load_config("configs/smoke.yaml", [
        f"data.store_dir={tmp_path / 'store'}",
        f"log.out_dir={tmp_path / 'out'}",
        "train.compile_encoder_decoder=true"])
    with pytest.raises(SystemExit) as e:
        loop.train(cfg, gpu=-1)
    assert e.value.code == 0
    ck = load_checkpoint(tmp_path / "out" / "smoke" / "model.pt")
    assert ck["step"] == 5 and "opt" in ck and "train_state" in ck
