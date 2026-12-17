"""`train.compile_encoder_decoder`: the encoder and decoder compiled in
place, layer by layer where they run layers under gradient
checkpointing."""
import copy
import os

import pytest
import torch
import torch.utils.checkpoint

from georvq.config import Config, load_config, migrate
from georvq.data.build import build_synthetic_store
from georvq.factory import build_model


def test_off_by_default_and_distinct_from_the_retired_field():
    cfg = load_config("configs/smoke.yaml", [])
    assert cfg.train.compile_encoder_decoder is False
    raw = cfg.model_dump(mode="json")
    raw["train"]["compile"] = True
    assert Config.model_validate(migrate(raw)).train.compile_encoder_decoder \
        is False


def _model(raw_cfg, kind):
    """A tiny model with the given decoder kind and gradient checkpointing
    set on both modules, as the factory sets it from train.grad_ckpt."""
    if kind == "bank":
        from tests.test_decoder_bank import _cfg
        cfg = _cfg()
    else:
        raw = copy.deepcopy(raw_cfg)
        decoders = {
            "tiersum": {"kind": "tiersum", "dim": 32, "depth": 2, "heads": 4,
                        "map_px": [4, 8], "solo_hidden": 64,
                        "solo_layers": 2},
            "ladder": {"kind": "ladder", "dim": 32, "depth": 2, "heads": 4,
                       "head_feat": 8, "map_px": [4, 16], "solo_layers": 2}}
        if kind in decoders:
            raw["model"].update(depth_sampling="path",
                                decoder=decoders[kind])
        cfg = Config.model_validate(raw)
    model = build_model(cfg, torch.device("cpu"))
    model.tokenizer.grad_ckpt = model.decoder.grad_ckpt = True
    return model.train()


def _compiled_units(model, grad_ckpt):
    """The modules `_compile_encoder_decoder` calls `.compile()` on."""
    from georvq.train.loop import _compile_encoder_decoder
    units = []
    with pytest.MonkeyPatch.context() as m:
        m.setattr(torch.nn.Module, "compile",
                  lambda self, *a, **kw: units.append(self))
        _compile_encoder_decoder(model, grad_ckpt)
    return units


def _checkpointed(run):
    """The functions `run()` passes to torch.utils.checkpoint."""
    real, seen = torch.utils.checkpoint.checkpoint, []

    def recording_checkpoint(fn, *args, **kw):
        seen.append(fn)
        return real(fn, *args, **kw)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(torch.utils.checkpoint, "checkpoint", recording_checkpoint)
        run()
    return seen


def _within(units, module):
    return {id(u) for u in units if any(u is m for m in module.modules())}


@pytest.mark.parametrize("kind", ["attn", "tiersum", "ladder", "bank"])
def test_grad_ckpt_compiles_each_checkpointed_decoder_layer(tiny_raw_cfg,
                                                            kind):
    """The decoder's compiled units are the layers a training decode runs
    under checkpoint, with every tier prefix present in the batch so that
    every stage and bank member runs."""
    model = _model(tiny_raw_cfg, kind)
    units = _compiled_units(model, grad_ckpt=True)
    depths = [sp.depth for sp in model.specs]
    Ls = torch.tensor([depths[:k] + [0] * (len(depths) - k)
                       for k in range(1, len(depths) + 1)])
    zqs = [torch.randn(len(Ls), sp.cells, sp.dim) for sp in model.specs]
    checkpointed = _checkpointed(lambda: model.decode(zqs, Ls))
    assert checkpointed
    assert _within(units, model.decoder) == {id(f) for f in checkpointed}
    assert not any(u is model.decoder for u in units)


def test_grad_ckpt_compiles_each_encoder_layer_and_off_compiles_whole(
        tiny_raw_cfg):
    from georvq.train.loop import _checkpointed_layers
    model = _model(tiny_raw_cfg, "attn")
    units = _compiled_units(model, grad_ckpt=True)
    checkpointed = _checkpointed(
        lambda: model.tokenizer(torch.randn(2, 8, 16, 16)))
    assert checkpointed
    assert _within(units, model.tokenizer) == {id(f) for f in checkpointed}
    assert not any(u is model.tokenizer for u in units)
    whole = _compiled_units(model, grad_ckpt=False)
    assert [id(u) for u in whole] == [id(model.tokenizer), id(model.decoder)]
    assert _checkpointed_layers(torch.nn.Linear(2, 2)) is None


@pytest.mark.slow
@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_compiled_run_trains_and_keeps_the_state_dict_names(tmp_path,
                                                            grad_ckpt):
    from georvq.repro import load_checkpoint
    from georvq.train.loop import train
    build_synthetic_store(tmp_path / "store", n_chips=8, bands=8, chip_px=64,
                          shard_size=4)
    base = [f"data.store_dir={tmp_path / 'store'}", "train.steps=6",
            "train.val_interval=6", "train.save_interval=6",
            f"train.grad_ckpt={grad_ckpt}"]
    plain = train(load_config("configs/smoke.yaml", base + [
        f"log.out_dir={tmp_path / 'plain'}"]), gpu=-1)
    compiled = train(load_config("configs/smoke.yaml", base + [
        f"log.out_dir={tmp_path / 'compiled'}",
        "train.compile_encoder_decoder=true"]), gpu=-1)
    a = load_checkpoint(os.path.join(plain, "model.pt"))["model"]
    b = load_checkpoint(os.path.join(compiled, "model.pt"))["model"]
    assert list(a) == list(b)
    assert all(torch.isfinite(t).all() for t in b.values()
               if t.is_floating_point())


def test_compiled_run_makes_static_graphs_after_the_batch_ramp(
        tmp_path, monkeypatch):
    """Each batch size gets its own static graph: no graph compiled during
    a run with a batch ramp has a symbolic dimension, and the full batch
    after the ramp has a graph of its own."""
    import torch._dynamo
    from georvq.train.loop import train
    graphs = []

    def recording_backend(gm, example_inputs):
        graphs.append([tuple(t.shape) if isinstance(t, torch.Tensor) else t
                       for t in example_inputs])
        return gm.forward

    real_compile = torch.nn.Module.compile
    monkeypatch.setattr(torch.nn.Module, "compile", lambda self, **kw:
                        real_compile(self, backend=recording_backend))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    torch._dynamo.reset()
    build_synthetic_store(tmp_path / "store", n_chips=8, bands=8, chip_px=64,
                          shard_size=4)
    cfg = load_config("configs/smoke.yaml", [
        f"data.store_dir={tmp_path / 'store'}",
        f"log.out_dir={tmp_path / 'out'}", "train.steps=6",
        "train.val_interval=6", "train.save_interval=6",
        "train.batch_ramp.until=2", "train.batch_ramp.divisor=2",
        "train.compile_encoder_decoder=true"])
    automatic_dynamic = torch._dynamo.config.automatic_dynamic_shapes
    train(cfg, gpu=-1)
    assert torch._dynamo.config.automatic_dynamic_shapes == automatic_dynamic
    sizes = [d for g in graphs for x in g for d in
             (x if isinstance(x, tuple) else (x,))]
    assert not any(isinstance(d, torch.SymInt) for d in sizes)
    window = (cfg.model.bands, cfg.model.window, cfg.model.window)
    encoder_batches = {x[0] for g in graphs for x in g
                       if isinstance(x, tuple) and x[1:] == window}
    assert {cfg.train.batch_windows // 2, cfg.train.batch_windows} \
        <= encoder_batches
