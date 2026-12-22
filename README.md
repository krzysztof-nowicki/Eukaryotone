# Eukaryotone: BioSignal to Music Platform

Eukaryotone is an open-source platform for translating biological electrical recordings (plants, fungal mycelium, and an exploratory adult sleep EEG reference) into music without claiming to decode literal emotions in non-animal organisms. It pairs **Signal Gestalt** (a domain-agnostic 10 Hz contour-and-energy curve), **GestaltArchitecture / GestaltFlow** (a `BatchNorm`-free multi-rate flow-matched mel-spectrogram generator), and signal-conditioned **SoundFont MIDI synthesis** (`GeneralUser-GS.sf2` in solo `piano` and 5-instrument `ensemble` modes).

## Interactive Signal-to-Music Demo

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Live%20Demo-blue)](https://huggingface.co/spaces/ChrisCodos/Eukaryotone)

- **Try online**: Launch the interactive demo on **[Hugging Face Spaces](https://huggingface.co/spaces/ChrisCodos/Eukaryotone)**.
- **Run locally**: Supports `.edf`, `.wav`, `.csv`, `.mp3`, `.mid`, `.npz`, live microphone recording, and built-in organism presets in `demo_samples/`:

```bash
python demo_app.py
```

On Windows, you can also double-click [`launch_demo.bat`](launch_demo.bat). For deploying the Gradio Space, see [docs/HUGGINGFACE_SPACES_DEPLOY.md](docs/HUGGINGFACE_SPACES_DEPLOY.md).

### Required assets

The demo requires a model checkpoint and a SoundFont at these paths:

- **Model checkpoint:** `model/output/gestalt_flow_light_weight_classical_jazz_s2000_lr0.0005_b16_c8.0s.pth` ([download](https://huggingface.co/ChrisCodos/Gestalt-Light-Weight-v1.0/resolve/main/gestalt_flow_light_weight_classical_jazz_s2000_lr0.0005_b16_c8.0s.pth)). The `extended` checkpoint (`gestalt_flow_extended_classical_jazz_s2000_lr0.0004_b16_c8.0s.pth`) is also supported as a fallback.
- **SoundFont:** `soundfonts/GeneralUser-GS.sf2` ([source and download](https://github.com/mrbumpy409/GeneralUser-GS)).

These large assets are excluded from Git. For hosted deployments, set `EUKARYOTONE_CHECKPOINT_URL` and `EUKARYOTONE_SOUNDFONT_URL` as environment variables pointing to direct download URLs, and the app downloads missing files on startup. The app does not load an `.env` file automatically.

## Paper, Experiments & Results

TODO

## Sources

- [Free Music Archive](https://freemusicarchive.org/)
- [Figshare plant electrophysiology dataset (Madariaga et al., 2024)](https://figshare.com/s/65447c618656565467e6)
- [PhysioNet CAPSLPDB](https://physionet.org/content/capslpdb/1.0.0/)
- [Zenodo record 4430968 (Pleurotus mycelium)](https://zenodo.org/records/4430968)
- [Zenodo record 15571083](https://zenodo.org/records/15571083)
- [MusicNet dataset](https://www.kaggle.com/datasets/imsparsh/musicnet-dataset)
- [Jazz MIDI dataset](https://www.kaggle.com/datasets/saikayala/jazz-ml-ready-midi)
- [Jazz vs. classical music dataset](https://www.kaggle.com/datasets/benfitzgerald3132/jazz-vs-classical-music-classification)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use Eukaryotone in your work, see [CITATION.cff](CITATION.cff) or cite it using the BibTeX entry below (add the arXiv ID and Zenodo DOI once published):

```bibtex
@software{nowicki2026eukaryotone,
  author       = {Nowicki, Krzysztof},
  title        = {Eukaryotone: BioSignal to Music Platform},
  year         = {2026},
  url          = {https://github.com/krzysztof-nowicki/Eukaryotone},
  license      = {MIT}
}
```
