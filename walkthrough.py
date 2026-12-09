"""Planty walkthrough: every step of the pipeline, printed and plotted.

    raw file ─► Signal (NPZ) ─► gestalt f ─► (gestalt, mel) pairs ─► Dataset/DataLoader
             ─► model g ─► training ─► plant signal in, music out

    python walkthrough.py              # shows each figure, close the window to continue
    python walkthrough.py --no-show    # just saves the figures

Figures and WAV files go to walkthrough_output/. Every step also checks its
key facts with 'assert', so this file doubles as a simple end-to-end test:
if a step breaks, you see which one.
Training here is ONE short epoch on a subset: enough to see the loop work, not to
make good music. Real training: python -m model.gestalt_train
"""
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import pyplot as plt
from scipy.io import wavfile
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))

# pylint: disable=wrong-import-position
from data_classes.biosignal import BioSignal
from data_classes.musicsignal import MusicSignal
from data_explorer import GROUP_COLORS, INK, STYLE
from model.gestalt_dataset import GestaltMelodyDataset, list_prepared_files, split_files
from model.gestalt_generate import follow_scores
from model.baseline.gestalt_model import GestaltToMelodyBlackBox, check_output_format
from prepare_bio_dataset import pick_channel, prepare_bio_signal
from prepare_music_dataset import prepare_audio
from gestalt import FRAME_RATE, SAMPLE_RATE, extract_gestalt, mel_to_audio, resample_audio
from gestalt.extract import MIN_LOG_CHANGE, frame_features, robust_squash

SHOW = "--no-show" not in sys.argv
OUT = Path("walkthrough_output")
OUT.mkdir(exist_ok=True)
plt.rcParams.update(STYLE)
PLANT, MUSIC = GROUP_COLORS["plant"], GROUP_COLORS["music"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
np.random.seed(0)
random.seed(42)  # the Dataset picks crop positions with Python random


def step(title: str) -> None:
    """Print a section header banner for a walkthrough step."""
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


def show(fig_obj, fig_name: str) -> None:
    """Save a diagnostic figure to walkthrough_output/ and optionally display it."""
    fig_obj.tight_layout()
    fig_obj.savefig(OUT / f"{fig_name}.png", dpi=100)
    print(f"  [figure] {OUT / fig_name}.png")
    if SHOW:
        plt.show()
    plt.close(fig_obj)


def save_wav(clip_name: str, audio: np.ndarray) -> None:
    """Normalize and save mono float32 audio to walkthrough_output/."""
    audio = audio / max(float(np.abs(audio).max()), 1e-9) * 0.9
    wavfile.write(OUT / f"{clip_name}.wav", SAMPLE_RATE, audio.astype(np.float32))
    print(f"  [audio]  {OUT / clip_name}.wav")


# %% ------------------------------------------------------------------ STEP 1
# STEP 1 - converted signals.
# Every recording (WAV, CSV, EDF, MP3, MIDI) was converted once into an NPZ file.
# Loading gives a Signal: values (n_samples, n_channels), fs (samples per second),
# channel names, a time axis, plus metadata: BioMetadata (organism, species...)
# or MusicMetadata (author, music_type...). Everything after this only needs the Signal part.
step("STEP 1 - converted signals: what a plant and a song look like as data")

plant_path = next(Path("data_converted").glob("*Mimosa_1 Stimulus Tap*"), None) \
    or next(Path("data_converted").glob("*.npz"))
music_path = next(Path("music_data_converted/FAM").glob("Ada Jones - Taffy*"), None) \
    or next(Path("music_data_converted/FAM").glob("*.npz"))
plant = BioSignal.load(str(plant_path))
music = MusicSignal.load(str(music_path))

for name, sig in (("PLANT", plant), ("MUSIC", music)):
    print(f"\n{name}: {Path(sig.metadata.source).name if name == 'MUSIC' else plant_path.stem}")
    print(f"  values shape   {sig.values.shape}   (n_samples, n_channels), dtype {sig.values.dtype}")
    print(f"  fs             {sig.fs:g} Hz  ->  duration {sig.duration:.1f} s")
    print(f"  channels       {sig.channels}")
    print(f"  first 5 values {np.round(sig.values[:5, 0], 4).tolist()}")
    print(f"  value range    {sig.values.min():.4g} .. {sig.values.max():.4g}")
    print(f"  metadata       {({k: v for k, v in vars(sig.metadata).items() if k != 'extra'})}")
    assert sig.values.ndim == 2 and sig.values.shape[1] == len(sig.channels)

fig, ax = plt.subplots(3, 1, figsize=(12, 7))
ax[0].plot(plant.time, plant.values[:, pick_channel(plant.values)], color=PLANT, linewidth=0.8)
ax[0].set_title(f"Plant: the whole recording ({plant.duration:.0f} s at {plant.fs:g} Hz)")
ax[0].set_xlabel("time (s)")
ax[1].plot(music.time, music.to_mono(), color=MUSIC, linewidth=0.3)
ax[1].set_title(f"Music: the whole song ({music.duration:.0f} s at {music.fs:g} Hz) - too dense to see the waves")
ax[1].set_xlabel("time (s)")
zoom = slice(int(30 * music.fs), int(30.05 * music.fs))
ax[2].plot(music.time[zoom] * 1000, music.to_mono()[zoom], color=MUSIC)
ax[2].set_title("Music zoomed to 50 ms: it oscillates hundreds of times per second, its mean is ~0")
ax[2].set_xlabel("time (ms)")
show(fig, "step1_signals")


# STEP 2 - the gestalt f: any signal -> 2 slow curves, 10 frames per second, values in [0, 1].
# The signal is cut into n_frames windows. Per window:
#   trend    = mean            (slow movement: where is the signal)
#   rms      = spread          (how much is happening inside the window)
#   centroid = oscillation speed in the window (pitch / brightness)
# Then  w = how much of the movement is slow  (plants ~1, music ~0)
#   contour = w * squash(trend) + (1 - w) * squash(log centroid)
#   energy  = squash(log rms)
# squash = robust tanh around the median: units disappear, a still signal sits at 0.5.
# The length is your choice: n_frames = music seconds * 10. I mapped the plant onto 60 s
step("STEP 2 - the gestalt f: the same function for a plant and for music")

PLANT_SECONDS = 60.0
MUSIC_SECONDS = 30.0
PLANT_CHANNEL = pick_channel(plant.values)  # the electrode with the most signal, as prepare_bio_dataset.py does
plant_x = plant.to_mono(PLANT_CHANNEL)
music_x = resample_audio(music.to_mono(), music.fs, SAMPLE_RATE)[:int(MUSIC_SECONDS * SAMPLE_RATE)]

fig, axes = plt.subplots(4, 2, figsize=(13, 10))
for col, (label, x, n_frames, color) in enumerate((
        ("plant", plant_x, int(PLANT_SECONDS * FRAME_RATE), PLANT),
        ("music", music_x, int(MUSIC_SECONDS * FRAME_RATE), MUSIC))):
    gestalt, info = extract_gestalt(x, n_frames, return_info=True)
    feats = frame_features(np.asarray(x, dtype=np.float64), n_frames) if not info["stretched"] else None
    t = np.arange(n_frames) / FRAME_RATE
    print(f"\n{label}: {len(x):,} samples -> gestalt {gestalt.shape}  (2 curves x {n_frames} frames)")
    print(f"  samples per frame {info['samples_per_frame']:.0f}, stretched first: {info['stretched']}")
    print(f"  w = {info['w']:.3f}   ->  contour = {info['w']:.2f} * trend + {1 - info['w']:.2f} * pitch")
    print(f"  contour first 5 frames {[round(float(v), 3) for v in gestalt[0, :5]]}")
    assert gestalt.shape == (2, n_frames) and gestalt.min() >= 0 and gestalt.max() <= 1

    axes[0, col].plot(np.linspace(0, n_frames / FRAME_RATE, len(x)), x, color=color, linewidth=0.3)
    axes[0, col].set_title(f"{label}: input ({len(x):,} samples)")
    if feats is not None:
        axes[1, col].plot(t, robust_squash(feats["trend"]), color=INK, label="trend (squashed)")
        pitch = robust_squash(np.log1p(feats["centroid"]), abs_floor=MIN_LOG_CHANGE)
        axes[1, col].plot(t, pitch, color=color, label="pitch / centroid (squashed)")
        axes[1, col].legend(loc="upper right")
    axes[1, col].set_title(f"per-frame measures; w = {info['w']:.2f} picks which one becomes the contour")
    axes[2, col].plot(t, gestalt[0], color=INK)
    axes[2, col].set_title("gestalt channel 0: contour")
    axes[3, col].plot(t, gestalt[1], color=INK)
    axes[3, col].set_title("gestalt channel 1: energy")
    for row in (1, 2, 3):
        axes[row, col].set_ylim(0, 1)
        axes[row, col].axhline(0.5, color="#8a8984", linewidth=0.8, linestyle=":")
    axes[3, col].set_xlabel("music time (s)")
show(fig, "step2_gestalt")


# STEP 3 - a training pair from music: (gestalt, mel spectrogram).
step("STEP 3 - music -> training pair (input gestalt, target mel)")

gestalt_pair, mel_pair = prepare_audio(music_x, SAMPLE_RATE)
print(
    f"gestalt {gestalt_pair.shape}   = 2 curves x {gestalt_pair.shape[1]} frames "
    f"({gestalt_pair.shape[1] / FRAME_RATE:.0f} s)"
)
print(f"mel      {mel_pair.shape}  = 80 bands x {mel_pair.shape[1]} frames (100 per second)")
print(f"ratio    {mel_pair.shape[1] // gestalt_pair.shape[1]} mel frames per gestalt frame")
print(f"mel values {mel_pair.min():.2f} .. {mel_pair.max():.2f}, mean {mel_pair.mean():.2f}")
assert mel_pair.shape == (80, gestalt_pair.shape[1] * 10)

fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True, height_ratios=[1, 2])
t_gestalt = np.arange(gestalt_pair.shape[1]) / FRAME_RATE
ax[0].plot(t_gestalt, gestalt_pair[0], color=MUSIC, label="contour")
ax[0].plot(t_gestalt, gestalt_pair[1], color=INK, label="energy")
ax[0].set_ylim(0, 1)
ax[0].legend(loc="upper right")
ax[0].set_title("INPUT: gestalt (10 frames/s)")
ax[1].grid(False)
ax[1].imshow(mel_pair, origin="lower", aspect="auto", cmap="magma",
             extent=[0, mel_pair.shape[1] / 100, 0, 80])
ax[1].set_title("TARGET: mel spectrogram (100 frames/s, 80 bands)")
ax[1].set_xlabel("time (s)")
ax[1].set_ylabel("mel band (low -> high)")
show(fig, "step3_training_pair")
save_wav("step3_mel_to_audio", mel_to_audio(mel_pair[:, :1000]))  # first 10 s


# STEP 4 - Dataset and DataLoader.
step("STEP 4 - Dataset: random 4 s crops, batched")

folders = [d for d in ("data_prepared/music", "data_prepared/midi") if Path(d).exists()]
all_files = list_prepared_files(folders)
train_files, val_files = split_files(all_files, val_fraction=0.1, seed=0)
rng = np.random.default_rng(0)
N_TRAIN = 200  # a subset keeps the demo epoch short
train_subset = [train_files[i] for i in sorted(rng.choice(len(train_files), min(N_TRAIN, len(train_files)), False))]
val_subset = val_files[:40]
CROP = 40
train_set = GestaltMelodyDataset(train_subset, crop_frames=CROP, samples_per_file=4, cache=False)
val_set = GestaltMelodyDataset(val_subset, crop_frames=CROP, samples_per_file=2, deterministic=True, cache=False)
loader = DataLoader(train_set, batch_size=16, shuffle=True, drop_last=True)
val_loader = DataLoader(val_set, batch_size=16)

gestalt_b, mel_b = next(iter(loader))
print(f"prepared files: {len(all_files)} in {folders}  ->  train {len(train_files)}, val {len(val_files)}")
print(f"this demo uses {len(train_set.files)} train songs x 4 crops = {len(train_set)} examples, "
      f"{len(loader)} batches")
print(f"one example: gestalt {tuple(train_set[0][0].shape)}, mel {tuple(train_set[0][1].shape)}")
print(f"one batch:   gestalt {tuple(gestalt_b.shape)}, mel {tuple(mel_b.shape)}   (B, channels, time)")
assert gestalt_b.shape == (16, 2, CROP) and mel_b.shape == (16, 80, CROP * 10)

fig, axes = plt.subplots(2, 4, figsize=(14, 5), height_ratios=[1, 2])
for i in range(4):
    axes[0, i].plot(gestalt_b[i, 0], color=MUSIC)
    axes[0, i].plot(gestalt_b[i, 1], color=INK)
    axes[0, i].set_ylim(0, 1)
    axes[0, i].set_title(f"crop {i}: gestalt (2, {CROP})")
    axes[1, i].grid(False)
    axes[1, i].imshow(mel_b[i], origin="lower", aspect="auto", cmap="magma")
    axes[1, i].set_title(f"mel (80, {CROP * 10})")
show(fig, "step4_batch")


# STEP 5 - the model g: (B, 2, T) -> (B, 80, 10T), values in [0, 1].
step("STEP 5 - the model: what happens to a batch inside it")

model = GestaltToMelodyBlackBox().to(DEVICE)
print(model)
print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
hooks = [getattr(model, name).register_forward_hook(
    lambda _m, _i, out, name=name: print(f"  after {name:8s} {tuple(out.shape)}"))
    for name in ("inp", "context", "up", "refine", "out")]
print(f"  input          {tuple(gestalt_b.shape)}")
with torch.no_grad():
    untrained = model(gestalt_b.to(DEVICE)).cpu()
for h in hooks:
    h.remove()
check_output_format(untrained, gestalt_b)  # the contract every model must keep
print(f"  output         {tuple(untrained.shape)}  in [{untrained.min():.2f}, {untrained.max():.2f}] -> format OK")


# STEP 6 - training: one epoch.
step("STEP 6 - training loop: one epoch")


def evaluate(net):
    """Compute mean validation L1 loss for the walkthrough model."""
    net.eval()
    with torch.no_grad():
        val_losses = [F.l1_loss(net(s.to(DEVICE)), m.to(DEVICE)).item() for s, m in val_loader]
    net.train()
    return float(np.mean(val_losses))


mean_frame = torch.stack([train_set[i][1].mean(dim=1) for i in range(0, len(train_set), 4)]).mean(0)
baseline = float(np.mean([F.l1_loss(mean_frame.view(1, -1, 1).expand_as(m), m).item() for _, m in val_loader]))
val_crop_gestalt, val_crop_mel = val_set[0]
before = model(val_crop_gestalt[None].to(DEVICE)).detach().cpu()[0]
print(f"before training: val L1 {evaluate(model):.4f}   (mean-mel baseline {baseline:.4f})")

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
losses = []
for i, (gestalt, mel) in enumerate(loader):
    gestalt, mel = gestalt.to(DEVICE), mel.to(DEVICE)
    prediction = model(gestalt)
    loss = F.l1_loss(prediction, mel)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    losses.append(loss.item())
    if i % 10 == 0:
        print(f"  batch {i:3d}/{len(loader)}  in {tuple(gestalt.shape)} -> out {tuple(prediction.shape)}  "
              f"L1 {loss.item():.4f}")
val_after = evaluate(model)
print(f"after 1 epoch:   val L1 {val_after:.4f}   (mean-mel baseline {baseline:.4f})")
assert losses[-1] < losses[0], "training loss did not go down at all"
after = model(val_crop_gestalt[None].to(DEVICE)).detach().cpu()[0]

fig = plt.figure(figsize=(13, 7))
grid = fig.add_gridspec(2, 3)
ax = fig.add_subplot(grid[0, :])
ax.plot(losses, color=MUSIC, label="train L1 per batch")
ax.axhline(baseline, color=INK, linestyle="--", linewidth=1, label="mean-mel baseline (val)")
ax.axhline(val_after, color=PLANT, linewidth=1.5, label="val L1 after the epoch")
ax.set_xlabel("batch")
ax.set_title("Loss during one epoch")
ax.legend(loc="upper right")
for k, (img, panel_title) in enumerate(((val_crop_mel, "target (real song, unseen)"),
                                        (before, "prediction before training"),
                                        (after, "prediction after 1 epoch"))):
    a = fig.add_subplot(grid[1, k])
    a.grid(False)
    a.imshow(img, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=1)
    a.set_title(panel_title)
show(fig, "step6_training")


# STEP 7 - Stage 1: Plant Signal -> 2-Line Gestalt -> Mel Spectrogram.
step("STEP 7 - Stage 1: Plant Signal -> 2-Line Gestalt -> Mel Spectrogram (Returned First)")

ckpt_path = Path("model/output/gestalt_blackbox.pth")
if not ckpt_path.exists():
    ckpt_path = Path("model/output/skeleton_blackbox.pth")
gen_model = None
if ckpt_path.exists():
    try:
        from model.gestalt_generate import load_model  # pylint: disable=import-outside-toplevel,ungrouped-imports
        gen_model, _ = load_model(str(ckpt_path), DEVICE)
        print(f"using trained checkpoint {ckpt_path}")
    except Exception as exc:  # pylint: disable=broad-exception-caught
        print(f"could not load checkpoint ({exc}), using 1-epoch model from step 6")
        gen_model = model
else:
    gen_model = model
    print("no checkpoint found, using the 1-epoch model from step 6")
gen_model.eval()

plant_gestalt, plant_info = prepare_bio_signal(plant, PLANT_SECONDS)
with torch.no_grad():
    gestalt_tensor = torch.from_numpy(plant_gestalt)[None].to(DEVICE)
    plant_mel = gen_model(gestalt_tensor)
check_output_format(plant_mel, gestalt_tensor)
plant_mel = plant_mel[0].cpu().numpy()
scores = follow_scores(plant_gestalt, plant_mel)
print(f"plant gestalt {plant_gestalt.shape} (channel {plant_info['channel']}, w={plant_info['w']:.2f})"
      f" -> mel {plant_mel.shape}")
print(f"follow scores: contour {scores['contour_follow']:+.2f}, energy {scores['energy_follow']:+.2f}")

np.save(OUT / "step7_plant_mel.npy", plant_mel)
print(f"  [spectrogram] saved raw mel array to {OUT / 'step7_plant_mel.npy'}")

fig, ax = plt.subplots(3, 1, figsize=(12, 8), height_ratios=[1, 1, 2])
ax[0].plot(plant.time, plant.values[:, plant_info["channel"] or 0], color=PLANT, linewidth=0.8)
ax[0].set_title(f"plant recording ({plant.duration:.0f} s)")
ax[0].set_xlabel("recording time (s)")
t_gestalt = np.arange(plant_gestalt.shape[1]) / FRAME_RATE
ax[1].plot(t_gestalt, plant_gestalt[0], color=PLANT, label="contour")
ax[1].plot(t_gestalt, plant_gestalt[1], color=INK, label="energy")
ax[1].set_ylim(0, 1)
ax[1].legend(loc="upper right")
ax[1].set_title(f"its gestalt, mapped onto {PLANT_SECONDS:.0f} s of music")
ax[2].grid(False)
ax[2].imshow(plant_mel, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=1,
             extent=[0, plant_mel.shape[1] / 100, 0, 80])
ax[2].set_title(f"generated music (mel)  ·  follow: contour {scores['contour_follow']:+.2f}, "
                f"energy {scores['energy_follow']:+.2f}")
ax[2].set_xlabel("music time (s)")
show(fig, "step7_plant_to_music")

# STEP 8 - Stage 2: Spec2Audio Shootout.
step("STEP 8 - Stage 2: Testing Different Spec2Audio Methods on the Spectrogram")

from model.gestalt_generate import mel_to_wav  # pylint: disable=ungrouped-imports

# Method A: Algorithmic Phase Retrieval (Griffin-Lim) - fast, dependency-free, metallic
print("\n[Spec2Audio 1] Griffin-Lim (Algorithmic Phase Retrieval):")
audio_griffinlim = mel_to_wav(plant_mel, vocoder="griffinlim", griffin_lim_iters=32)
if audio_griffinlim is not None:
    save_wav("step8_spec2audio_griffinlim", audio_griffinlim)

# Method B: Digital Instrument (SoundFont Piano) - note-based synthesis, hiss-free
print("\n[Spec2Audio 2] Digital Instrument (SoundFont Acoustic Grand Piano):")
try:
    audio_piano = mel_to_wav(plant_mel, vocoder="piano")
    if audio_piano is not None:
        save_wav("step8_spec2audio_piano", audio_piano)
except Exception as exc:  # pylint: disable=broad-except
    print(f"  SoundFont piano test skipped: {exc}")

# Method C: Custom Spec2Audio Callable / Experimental Model
print("\n[Spec2Audio 3] Custom Callable Pipeline Hook:")
# Demonstrates how any researcher can plug in a custom function fn(mel) -> audio:
def simple_custom_synthesizer(mel_spec: np.ndarray) -> np.ndarray:
    """Example custom synthesizer: applies Griffin-Lim with 8 iterations for high-speed draft audio."""
    return mel_to_audio(mel_spec, n_iter=8)

audio_custom = mel_to_wav(plant_mel, vocoder=simple_custom_synthesizer)
if audio_custom is not None:
    save_wav("step8_spec2audio_custom", audio_custom)

print(f"figures and audio: {OUT.resolve()}")
