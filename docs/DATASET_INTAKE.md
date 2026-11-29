# Dataset Intake

The application now uses the retained paired dB/mV CSVs as its learned signal-pattern
dataset. It conditions a synthetic inspection on the four user inputs and preserves
the source plate IDs in the report. This is a reproducible synthesis path, not a
claim that the unavailable original HQGAN checkpoint has been recovered.

## Preferred Organization

```text
PLATE_WISE_DATA/
  PLATE_ID/
    surface_image.jpg
    *.ply
    *.csv
    C-scan or inspection file
```

The exact filenames and schemas are not assumed. The plate directory name is the association key.

## Required Information Before Training

- A representative sample of plate directories.
- Confirmation that each modality in a plate directory belongs to the same physical plate.
- The intended C-scan or inspection target files for training.
- The C-scan file format, dimensions, units, and intensity meaning.
- CSV column definitions and units.
- PLY coordinate units, coordinate system, and available attributes.
- The YOLO task definition, class names, annotations, and checkpoint status.
- The intended prediction target and train/validation/test split policy.
- The evaluation metrics and reference comparison procedure.

## What Can Be Done Before the Dataset

- Plate discovery and path-safety validation.
- Modality association checks.
- Surface-image and PLY boundary validation.
- Batch validation through `--validate-all`.
- Stage orchestration and structured error propagation.

## What Still Requires Additional Verified Metadata

- Actual YOLO training or inference configuration.
- Point-cloud feature extraction choices.
- Multimodal fusion implementation.
- Quantitative C-scan prediction accuracy and model training metrics.
- Training losses, metrics, checkpoints, and research evaluation.

Do not rename or transform files before intake. Preserve the original plate IDs and raw files so processing remains traceable.