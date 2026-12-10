"""Essential end-to-end tests for dataset prep, bio processing, training, and audio synthesis."""
import numpy as np
import pytest
import torch

from data_classes.biosignal import BioSignal
from gestalt import FRAME_RATE
from gestalt.midi_synth import mel_to_ensemble_midi, mel_to_notes, synthesize_instrument
from model.architectures import build_model
from model.gestalt_dataset import GestaltMelodyDataset, split_files
from model.gestalt_generate import (
    follow_scores,
    generate_mel,
    generate_music,
    generate_spectrogram,
    mel_to_wav,
)
from model.gestalt_train import train
from prepare_bio_dataset import pick_channel, prepare_bio_signal


def test_dataset_split_and_aligned_crops(music_dir):
    """Verify song-level splitting, aligned (gestalt, mel) crops, and too-short file rejection."""
    files = sorted(music_dir.glob("*.npz"))
    train_files, val_files = split_files(files, val_fraction=0.25)
    assert len(val_files) == 1 and not set(train_files) & set(val_files)

    ds = GestaltMelodyDataset(train_files, crop_frames=40, samples_per_file=2)
    sk, mel = ds[0]
    assert sk.shape == (2, 40) and mel.shape == (80, 400)
    with np.load(train_files[0]) as d:
        # pylint: disable=no-member,unsubscriptable-object
        full_sk, full_mel = d["gestalt"], d["mel"].astype(np.float32)
        start = int(np.where(full_sk[0, :len(full_sk[0]) - 39] == sk[0, 0].item())[0][0])
    assert np.allclose(mel.numpy(), full_mel[:, start * 10:(start + 40) * 10])

    with pytest.raises(RuntimeError):
        GestaltMelodyDataset(files, crop_frames=10_000)


def test_bio_prep_notch_and_auto_channel():
    """Verify dead-electrode skipping and 50 Hz notch filtering recover clean gestalt tracking."""
    fs = 1000.0
    t = np.arange(10_000) / fs
    dead = np.zeros_like(t)
    clean = np.sin(2 * np.pi * 0.5 * t)
    hum = 10.0 * np.sin(2 * np.pi * 50.0 * t)
    assert pick_channel(np.stack([dead, clean], axis=1)) == 1

    bio_noisy = BioSignal.from_parts(np.stack([dead, clean + hum], axis=1), fs, ["dead", "ch1"], organism="plant")
    _, info_raw = prepare_bio_signal(bio_noisy, seconds=20, notch=None)
    _, info_notch = prepare_bio_signal(bio_noisy, seconds=20, notch=50.0)
    assert info_raw["w"] < 0.5 and info_notch["w"] > 0.95 and info_notch["channel"] == 1


def test_short_training_then_plant_inference(music_dir, tmp_path):
    """Verify training reduces loss and produces valid mel + follow scores on a bio recording."""
    ckpt = tmp_path / "model.pth"
    model, history = train(
        str(music_dir),
        "blackbox",
        steps=60,
        batch_size=4,
        crop_seconds=4.0,
        device="cpu",
        checkpoint=str(ckpt),
        log_every=20,
        enable_mlflow=False,
    )
    assert ckpt.exists() and history[-1]["train_l1"] < history[0]["train_l1"]

    t = np.arange(300_000) / 10_000
    plant = BioSignal.from_parts((np.sin(2 * np.pi * t / 30) * 800 + np.random.randn(len(t)) * 20)[:, None],
                                 10_000, ["ch1"], organism="plant")
    gestalt, info = prepare_bio_signal(plant, seconds=20)
    assert gestalt.shape == (2, 20 * FRAME_RATE) and info["w"] > 0.9

    mel = generate_mel(model, gestalt, "cpu")
    assert mel.shape == (80, 20 * FRAME_RATE * 10)
    scores = follow_scores(gestalt, mel)
    assert set(scores) >= {"contour_follow", "energy_follow", "pace_follow", "spectral_flux"}


def test_audio_synthesis_and_adaptive_rhythm(tmp_path, monkeypatch):
    """Verify decoupled spectrogram -> audio pipeline and adaptive-rhythm MIDI note subdivision."""
    dummy = build_model("blackbox", upsample=10)
    ckpt = tmp_path / "dummy.pth"
    torch.save({"model_name": "blackbox", "model_state": dummy.state_dict(), "upsample": 10}, ckpt)

    mel, _, _ = generate_spectrogram("ramp", checkpoint=str(ckpt), seconds=5.0)
    assert mel.shape == (80, 500)

    monkeypatch.setattr("model.gestalt_generate.mel_to_audio",
                        lambda m, n_iter=32: np.ones(1600, dtype=np.float32) * 0.8)
    assert mel_to_wav(mel, vocoder=None) is None
    assert mel_to_wav(mel[:, :10], vocoder="griffinlim", griffin_lim_iters=2) is not None
    res_m, res_a = generate_music("flat", checkpoint=str(ckpt), vocoder="griffinlim", seconds=5.0, contrast=False)
    assert res_m.shape == (80, 500) and res_a.shape == (1600,)

    # Adaptive rhythm emits more notes in high-flux bursts than calm sections
    flux_mel = np.full((80, 800), 0.05, dtype=np.float32)
    flux_mel[12:18, :400] = 0.70
    for start in range(400, 800, 10):
        hi = 8 if (start // 10) % 2 == 0 else 26
        flux_mel[hi:hi + 8, start:start + 6] = 0.90
    notes = mel_to_notes(flux_mel, harmonize=False, note_step_seconds=0.25, adaptive_rhythm=True)
    assert len([n for n in notes if n.start >= 4.0]) > len([n for n in notes if n.start < 4.0]) * 2

    # Ensemble synthesis uses harmonic template projection + multi-instrument CC expression
    pm_ens = mel_to_ensemble_midi(flux_mel, scale="pentatonic")
    pm_fast = mel_to_ensemble_midi(flux_mel, scale="pentatonic", note_step_seconds=0.25, phrase_seconds=0.85)
    assert len(pm_ens.instruments) == 5
    ens_notes = sum(len(inst.notes) for inst in pm_ens.instruments)
    fast_notes = sum(len(inst.notes) for inst in pm_fast.instruments)
    assert 0 < ens_notes < fast_notes
    assert any(len(inst.control_changes) > 0 for inst in pm_ens.instruments)

    def fake_soundfont_render(pm, soundfont_path=None, fs=16000):
        assert pm.instruments
        assert soundfont_path is not None
        return np.full(fs, 0.1, dtype=np.float32)

    monkeypatch.setattr(
        "gestalt.midi_synth.render_midi_soundfont",
        fake_soundfont_render,
    )
    audio_ens = synthesize_instrument(flux_mel, mode="ensemble")
    assert audio_ens.dtype == np.float32 and audio_ens.ndim == 1 and len(audio_ens) > 0
    pm_acoustic = mel_to_ensemble_midi(flux_mel, ensemble_instruments="acoustic")
    assert len(pm_acoustic.instruments) == 4
    pm_muted = mel_to_ensemble_midi(flux_mel, ensemble_instruments={"pad": None, "lead": "flute"})
    assert len(pm_muted.instruments) == 4
