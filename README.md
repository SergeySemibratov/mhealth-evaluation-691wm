# MHEALTH Evaluation · COMPSCI 691WM

How well do spiking neural networks recognize activities from wearable accelerometer data when the test participant was held out of training? This case study summarizes the MHEALTH experiments I led in the Cross-Axial SNN project with Tom Wang at UMass Amherst. My work covered signal preprocessing, training, evaluation, and analysis for the MHEALTH track.

## Study design

Each 10-second window contained 300 timesteps at 30 Hz. The encoder projected acceleration onto three 224 × 224 planes. In five folds, each test participant was separate from the validation participant and the eight training participants. Model checkpoints were selected using validation macro-F1. All three conditions were evaluated on the same 638 test windows across the five folds.

## Results

| Condition | Mean participant macro-F1 | Sample SD |
| --- | ---: | ---: |
| Baseline, 1 × 1 marker | 0.6010 | 0.0516 |
| Vision pipeline | 0.5850 | 0.1088 |
| Baseline, 3 × 3 marker | 0.5810 | 0.0504 |

[Per-participant results](results.csv) are rounded to four decimal places. The Vision pipeline and the larger baseline marker both had lower mean scores under these settings. The Vision comparison changed multiple parts of the pipeline, including depth and encoding behavior. The matched marker comparison varied marker size within the baseline. Both comparisons were exploratory and used five test participants and one initialization seed.

## Code and data

- [Original MHEALTH code, configuration, and results](https://github.com/TomWang22/crossaxial-snn/tree/mhealth-sergey)
- [Combined report with methods and results](https://github.com/TomWang22/crossaxial-snn/blob/mhealth-sergey/report/mhealth_complete_research_results.pdf)
- [UCI MHEALTH dataset, Banos, Garcia, and Saez](https://doi.org/10.24432/C5TW22)
