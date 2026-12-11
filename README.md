# MHEALTH Evaluation · COMPSCI 691WM

How well do spiking neural networks recognize activities from wearable accelerometer data when the test participant was held out of training? This case study summarizes the MHEALTH experiments I led in the Cross-Axial SNN project with Tom Wang at UMass Amherst. My work covered signal preprocessing, training, evaluation, and analysis for the MHEALTH track.

## Reproduce the results

Run [analyze_results.py](analyze_results.py) from this repository with Python 3.8 or later. It uses the standard library and works offline with the included data.

```sh
python3 analyze_results.py
```

The script reads [confusion_counts.csv](confusion_counts.csv), recomputes macro-F1 for each test participant, and checks the fifteen scores against [results.csv](results.csv). It then reports the mean and sample standard deviation for each condition. Macro-F1 averages the F1 scores of all eleven activity classes, counting a class with a zero denominator as zero.

## Study design

Each 10-second window contained 300 timesteps at 30 Hz. The encoder projected acceleration onto three 224 × 224 planes. In five folds, each test participant was separate from the validation participant and the eight training participants. Model checkpoints were selected using validation macro-F1. All three conditions were evaluated on the same 638 test windows across the five folds.

## Results

| Condition | Mean participant macro-F1 | Sample SD |
| --- | ---: | ---: |
| Baseline, 1 × 1 marker | 0.6010 | 0.0516 |
| Vision pipeline | 0.5850 | 0.1088 |
| Baseline, 3 × 3 marker | 0.5810 | 0.0504 |

[Per-participant results](results.csv) are rounded to four decimal places. The Vision pipeline and the larger baseline marker both had lower mean scores under these settings. The Vision comparison changed multiple parts of the pipeline, including depth and encoding behavior. The matched marker comparison varied marker size within the baseline. Both comparisons were exploratory and used five test participants and one initialization seed.

## Data provenance

Each CSV row contains the number of windows in one observed combination of condition, test participant, true activity ID, and predicted activity ID. The counts were derived from fifteen saved prediction reports at [commit `72c210a`](https://github.com/TomWang22/crossaxial-snn/tree/72c210a05db1c741f923ba2b87ed9146271fb3bc/report/data). The CSV contains aggregate counts. The upstream reports define the activity IDs.

With a local checkout of that commit, verify the bundled counts against the original predictions or generate a fresh data file:

```sh
python3 analyze_results.py --source-dir /path/to/crossaxial-snn/report/data
python3 analyze_results.py --source-dir /path/to/crossaxial-snn/report/data --export-counts regenerated.csv
```

This reproduces evaluation metrics from saved predictions. Model training and inference use the original repository.

- [Original MHEALTH code, configuration, and results](https://github.com/TomWang22/crossaxial-snn/tree/mhealth-sergey)
- [Combined report with methods and results](https://github.com/TomWang22/crossaxial-snn/blob/mhealth-sergey/report/mhealth_complete_research_results.pdf)
- [UCI MHEALTH dataset, Banos, Garcia, and Saez](https://doi.org/10.24432/C5TW22)
