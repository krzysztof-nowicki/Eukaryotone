# Eukaryotone: BioSignal to Music Platform

Turning biosignals into music.

## Interactive Signal-to-Music Demo

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Live%20Demo-blue)](https://huggingface.co/spaces/ChrisCodos/Eukaryotone)
- **Try online**: Launch the interactive demo on **[Hugging Face Spaces](https://huggingface.co/spaces/ChrisCodos/Eukaryotone)**
- **Run locally**: Supports '.edf', '.wav', '.csv', '.mp3', '.mid', '.npz', live microphone recording, and built-in organism presets:

```
python demo_app.py
```

Or on Windows, double-click ['launch_demo.bat'](launch_demo.bat).

### Required assets

The demo requires a model checkpoint and a SoundFont. Download or provide them at these paths:

- **Model checkpoint:** 'model/output/gestalt_flow_light_weight_classical_jazz_s2000_lr0.0005_b16_c8.0s.pth' ([download](https://huggingface.co/ChrisCodos/Gestalt-Light-Weight-v1.0/resolve/main/gestalt_flow_light_weight_classical_jazz_s2000_lr0.0005_b16_c8.0s.pth)). The extended checkpoint can also be used.
- **SoundFont:** 'soundfonts/GeneralUser-GS.sf2' ([source and download](https://github.com/mrbumpy409/GeneralUser-GS)).

These large assets are not included in the repository. For hosted deployments, set 'EUKARYOTONE_CHECKPOINT_URL' and 'EUKARYOTONE_SOUNDFONT_URL' as environment variables to direct download URLs; the app downloads missing assets at startup. The app does not load an '.env' file automatically.

## Experiments & Results

Experiment reports and results are a work in progress.

## Sources

- [Free Music Archive](https://freemusicarchive.org/)
- [Figshare dataset](https://figshare.com/s/65447c618656565467e6)
- [PhysioNet ADFECGDB](https://physionet.org/content/adfecgdb/1.0.0/)
- [PhysioNet CAPSLPDB](https://physionet.org/content/capslpdb/1.0.0/)
- [Zenodo record 4430968](https://zenodo.org/records/4430968)
- [Zenodo record 15571083](https://zenodo.org/records/15571083)
- [MusicNet dataset](https://www.kaggle.com/datasets/imsparsh/musicnet-dataset)
- [Jazz MIDI dataset](https://www.kaggle.com/datasets/saikayala/jazz-ml-ready-midi)
- [Jazz vs. classical music dataset](https://www.kaggle.com/datasets/benfitzgerald3132/jazz-vs-classical-music-classification)

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Citation

If you use Eukaryotone in your work, see [CITATION.cff](CITATION.cff) or cite it using the BibTeX/LaTeX entry below:

'''bibtex
@software{nowicki2026eukaryotone,
  author       = {Nowicki, Krzysztof},
  title        = {Eukaryotone: BioSignal to Music Platform},
  year         = {2026},
  url          = {https://github.com/krzysztof-nowicki/Eukaryotone},
  license      = {MIT}
}
'''
