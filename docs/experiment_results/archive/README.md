# Experiment Results Archive

This folder contains a compact, GitHub-friendly archive of the Eukaryotone study outputs: the organism label dataset, CSV tables from Experiments 1 to 4, and five example `.wav` and `.mid` renders.

## Contents

- [organisms_dataset.csv](organisms_dataset.csv) - All 398 biological recordings (379 plants, 18 fungi, 1 adult sleep EEG) with species names, ecological labels (`water_preference`, `sunlight_preference`, `habitat_biome`, `growth_habit`, `lifespan_category`), `signaling_profile`, stimulus condition (`condition_state`, `is_stimulated`), and Signal Gestalt summary statistics.
- `results/` - CSV outputs from all four experiments:
  - Experiment 1 (model comparison on 12 plants): `exp1_family_summary.csv`, `exp1_per_sample_metrics.csv`
  - Experiment 2 (`A0` baseline MIDI across 398 recordings): `exp2_group_summaries.csv`, `exp2_statistical_tests.csv`, `exp2_stage_preservation_metrics.csv`, `exp2_stage_taxon_separation.csv`
  - Experiment 3 (CFG sweep and `A0` to `A5` MIDI ablations): `exp3_cfg_sweep.csv`, `exp3_ablation_summary.csv`, `exp3_400_preservation.csv`, `exp3_400_statistical_tests.csv`
  - Experiment 4 (`A5` anchored MIDI across 398 recordings): `exp4_generated_music_metrics.csv`, `exp4_group_summaries.csv`, `exp4_statistical_tests.csv`, `exp4_stage_preservation_metrics.csv`, `exp4_stage_taxon_separation.csv`
- `audio/` - Five representative ensemble `.wav` and `.mid` pairs from Experiment 4:
  - Fungi mycelium: [WAV](audio/fungi__resting_mycelium__GND_Matrix_Lab03__ensemble.wav), [MID](audio/fungi__resting_mycelium__GND_Matrix_Lab03__ensemble.mid)
  - Human sleep EEG reference: [WAV](audio/human_sleep__sleeping_adult_eeg__n16__ensemble.wav), [MID](audio/human_sleep__sleeping_adult_eeg__n16__ensemble.mid)
  - Rapid action-potential Venus flytrap (*Dionaea*, closing): [WAV](audio/Dionaea__stimulated_closing__BYB_Recording_2022-10-28_13_03_39__ensemble.wav), [MID](audio/Dionaea__stimulated_closing__BYB_Recording_2022-10-28_13_03_39__ensemble.mid)
  - Rapid action-potential *Mimosa* (tap stimulus): [WAV](audio/Mimosa__stimulated_tap__Ann%20Arbor%20Mimosa_2%20Stimulus%20Tap%20Distance%2040.00mm%20BYB_Recording_2021-07-26_17.14.33__ensemble.wav), [MID](audio/Mimosa__stimulated_tap__Ann%20Arbor%20Mimosa_2%20Stimulus%20Tap%20Distance%2040.00mm%20BYB_Recording_2021-07-26_17.14.33__ensemble.mid)
  - Slow variation-potential drought-tolerant herb (*Ruta*): [WAV](audio/Ruta__event_marked_experiment__BYB_Recording_2023-03-20_20.45.36__ensemble.wav), [MID](audio/Ruta__event_marked_experiment__BYB_Recording_2023-03-20_20.45.36__ensemble.mid)
