# Eukaryotone: BioSignal to Music Platform

Turning biosignals into music.

## Interactive Signal-to-Music Demo

Launch the research demo locally. It supports EDF, WAV, CSV, MP3, MIDI, and NPZ files, live microphone recording, and built-in organism presets.

Install the Python dependencies:

```
python -m pip install -r requirements.txt
```

Then start the app:

```
python demo_app.py
```


On Windows, you can instead double-click ['launch_demo.bat'](launch_demo.bat). It uses '.venv' if one exists; otherwise it runs the 'python' command on your PATH.

The demo also needs model weights and a SoundFont. Put the files at these paths:

- Model checkpoint: 'model/output/gestalt_flow_light_weight_classical_jazz_s2000_lr0.0005_b16_c8.0s.pth' ([download](https://huggingface.co/ChrisCodos/Gestalt-Light-Weight-v1.0/resolve/main/gestalt_flow_light_weight_classical_jazz_s2000_lr0.0005_b16_c8.0s.pth)). TODO: Add extended checkpoint option.
- SoundFont: 'soundfonts/GeneralUser-GS.sf2' ([source](https://github.com/mrbumpy409/GeneralUser-GS)).

Alternatively, set in .env 'EUKARYOTONE_CHECKPOINT_URL' and 'EUKARYOTONE_SOUNDFONT_URL' to direct download in the code.

## Experiments & Results

Experiment reports and results are WIP.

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
