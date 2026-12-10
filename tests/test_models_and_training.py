"""Essential tests for model contracts, presets, early stopping, and saved checkpoints."""
from pathlib import Path

import pytest
import torch
from torch import nn

from gestalt.vocoder_16k import DifferentiableMel16k, MultiResSTFTDiscriminator, MultiResolutionSTFTLoss, Vocos16k
from model.architectures import GestaltArchitecture, build_model
from model.benchmarking_tools import build_gestalt_and_baselines_suite
from model.gestalt_generate import load_model
from model.baseline.gestalt_model import check_output_format
from model.gestalt_train import build_loss, resolve_gestalt_preset, train
from model.losses import MelPatchGANDiscriminator

ACTIVE_MODELS = [
    "gestalt_architecture",
    "gestalt_flow",
    "typical_lstm",
    "typical_rcnn",
    "typical_cnn",
    "typical_transformer",
    "blackbox",
]


@pytest.mark.parametrize("model_name", ACTIVE_MODELS)
def test_active_model_contract_and_gradients(model_name: str) -> None:
    """Verify (B, 2, T) -> (B, 80, 10*T) in [0, 1] on even/odd T and finite gradients."""
    torch.manual_seed(0)
    model = build_model(model_name, n_mels=80, upsample=10)
    model.eval()
    for seq_len in (40, 37):
        x = torch.randn(2, 2, seq_len)
        with torch.no_grad():
            y = model(x)
        check_output_format(y, x, n_mels=80, upsample=10)

    model.train()
    model.zero_grad(set_to_none=True)
    x_train = torch.randn(2, 2, 37)
    if isinstance(model, GestaltArchitecture) and model.flow_matching:
        loss = model.compute_flow_loss(x_train, torch.rand(2, 80, 370))
    else:
        loss = model(x_train).pow(2).mean()
    loss.backward()
    bad = [
        n for n, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())
    ]
    assert not bad, f"{model_name}: invalid gradients for {bad}"


def test_gestalt_architecture_no_batchnorm_and_batch_invariance() -> None:
    """GestaltArchitecture has zero BatchNorm layers and matches eval outputs across B=1 vs B=2."""
    torch.manual_seed(42)
    m = GestaltArchitecture(in_channels=2, out_channels=80, scale_factor=10, channels=64)
    bn = [n for n, mod in m.named_modules() if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm))]
    assert not bn

    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    opt.zero_grad(set_to_none=True)
    torch.sigmoid(m(torch.randn(2, 2, 37))).pow(2).mean().backward()
    opt.step()

    m.eval()
    x1 = torch.randn(1, 2, 37)
    x2 = torch.cat([x1, torch.randn(1, 2, 37)], dim=0)
    with torch.no_grad():
        assert torch.allclose(m(x1)[0], m(x2)[0], atol=1e-5)


def test_presets_losses_and_suite_matrix(tmp_path) -> None:
    """Verify light_weight/extended presets, loss builders, and 16-run benchmark matrix."""
    lw_name, lw_kwargs, lw_train = resolve_gestalt_preset("light_weight")
    def_name, def_kwargs, _ = resolve_gestalt_preset("default", configs_path=tmp_path / "missing.json")
    _, ext_kwargs, ext_train = resolve_gestalt_preset("extended")

    assert lw_name == def_name == "light_weight" and lw_kwargs == def_kwargs
    assert lw_train["lr"] == 5e-4 and ext_train["lr"] == 4e-4
    assert sum(p.numel() for p in build_model("gestalt_architecture", **lw_kwargs).parameters()) == 3_042_400
    assert sum(p.numel() for p in build_model("gestalt_architecture", **ext_kwargs).parameters()) == 8_289_288

    pred, target = torch.rand(2, 80, 100), torch.rand(2, 80, 100)
    for loss_type in ("mel_spectral", "l1", "smooth_l1", "mse"):
        assert torch.isfinite(build_loss(loss_type)(pred, target))

    specs = build_gestalt_and_baselines_suite(steps=2000, patience=200, min_steps=1000)
    assert len(specs) == 16
    assert len([s for s in specs if s.group == "gestalt"]) == 8
    assert len([s for s in specs if s.group == "typical_baseline"]) == 8


def test_early_stopping_saves_best_checkpoint(music_dir, tmp_path) -> None:
    """Verify early stopping halts training and restores/saves the best validation checkpoint."""
    ckpt = tmp_path / "es_model.pth"
    _, history = train(
        data_dir=str(music_dir),
        model_name="blackbox",
        steps=100,
        batch_size=4,
        crop_seconds=4.0,
        device="cpu",
        checkpoint=str(ckpt),
        log_every=10,
        early_stopping_patience=20,
        early_stopping_min_steps=0,
        early_stopping_min_delta=10.0,
        enable_mlflow=False,
    )
    assert ckpt.exists() and len(history) < 10
    saved = torch.load(ckpt, map_location="cpu")
    assert saved["early_stopped"] is True
    assert saved["best_step"] == 10 and saved["stopped_step"] == 30


def test_saved_checkpoints_load_cleanly() -> None:
    """Verify every trained .pth checkpoint in model/output/ loads and runs inference."""
    pths = sorted(Path("model/output").glob("*.pth"))
    if not pths:
        pytest.skip("No trained checkpoints in model/output/")
    for pth in pths:
        model, upsample = load_model(str(pth), "cpu")
        assert upsample == 10
        with torch.no_grad():
            assert model(torch.rand(1, 2, 20)).shape == (1, 80, 200)


def test_vocos16k_and_flow_matching_contracts() -> None:
    """Verify Vocos16k exact 16 kHz / 100 fps iSTFT geometry, Flow loss, and PatchGAN shapes."""
    mel_fn = DifferentiableMel16k()
    vocos = Vocos16k(channels=64, num_layers=2)
    disc_stft = MultiResSTFTDiscriminator()
    mr_stft = MultiResolutionSTFTLoss()

    wav = torch.randn(2, 64 * 160)
    mel = mel_fn(wav, trim_frames=64)
    assert mel.shape == (2, 80, 64) and mel.min() >= 0.0 and mel.max() <= 1.0

    pred_wav = vocos(mel)
    assert pred_wav.shape == wav.shape and torch.isfinite(pred_wav).all()
    assert torch.isfinite(mr_stft(pred_wav, wav))
    logits, _ = disc_stft(pred_wav)
    assert len(logits) == 2

    flow = GestaltArchitecture(channels=64, num_blocks=1, flow_matching=True, flow_dilations=(1, 2), flow_steps=4)
    loss = flow.compute_flow_loss(torch.rand(2, 2, 20), torch.rand(2, 80, 200))
    assert torch.isfinite(loss)
    loss.backward()
    flow.eval()
    assert flow.cfg_scale == 3.5
    g_a, g_b = torch.zeros(1, 2, 20), torch.ones(1, 2, 20)
    with torch.no_grad():
        assert torch.allclose(flow(g_a), flow(g_a))
        assert torch.allclose(flow(torch.cat([g_a, g_b], dim=0))[0], flow(g_a)[0], atol=1e-5)
        assert not torch.allclose(flow(g_a), flow(g_b))

    disc_mel = MelPatchGANDiscriminator(base_channels=16)
    m_logits, m_feats = disc_mel(torch.rand(2, 80, 200))
    assert m_logits.shape[0] == 2 and len(m_feats) == 4
