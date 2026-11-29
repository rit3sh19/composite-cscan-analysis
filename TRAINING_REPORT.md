# Composite Damage Model Training Report

## Result at a glance

This was an exploratory, five-fold, physical-plate cross-validation run on 20
reviewed plates. It does **not** show a reliable improvement over the mean
training-matrix baseline for predicting the CSV signal values. Do not use this
model as an inspection substitute or as a validated deployment model.

The source is image-conditioned, but the experiment cannot establish that a
surface photo reliably determines internal damage. Verified material,
specimen-thickness, layup, and ply-count labels were unavailable; the model
used the explicit unknown-metadata token for every plate.

## Dataset audit

The reviewed mapping table contains 20 accepted, high-confidence plate
associations and one excluded plate. Associations were checked against the
visible plate ID, same-folder PLY/acquisition evidence, CSV/C-scan filenames,
and matching dB/mV coordinate grids. See the [mapping table](outputs/step1_data_check/reviewed_mapping_report.csv)
and [mapping evidence](outputs/step1_data_check/reviewed_mapping_report.json).

| CSV property | Observed |
|---|---|
| Native format | Separate dB and mV matrix CSVs; first row contains X coordinates, first column contains Y coordinates, and interior cells contain signal values |
| Generated prediction format | `x_mm,y_mm,dB,mV` |
| Coordinate system | X = width and Y = length; coordinates are millimetres |
| Native grid sizes | 15 plates at 100×100; 5 plates at 105×55 |
| Native coordinate extents | X: 0–99 mm or 0–54 mm; Y: 10–109 mm or 5–109 mm |
| Shared model grid | 100 rows × 55 columns; crop to X=0–54 mm and Y=10–109 mm, with no interpolation |
| Signal units | dB and mV, identified by the source channel filenames |
| Observed dB range | -71.1091 to -40.0095 |
| Observed mV range | 0.5566 to 19.9780 |
| Missing/non-finite signal cells | 0 in the accepted files; the strict parser rejects non-finite values |
| Verified model metadata | Material, specimen thickness, layup, and ply count are unknown for all accepted plates |

NC19 was excluded because its candidate CSVs contain conflicting content
versions; choosing one would be a guess. The `.ipp` acquisition setting
`Thickness = 5.0` was not treated as specimen thickness.

## Training and evaluation protocol

- Architecture: pretrained ResNet18 feature tokenizer → 3-layer Transformer
  encoder (`d_model=128`, 4 heads, dropout 0.1) → CNN Generator producing the
  two-channel 100×55 matrix.
- Split: five-fold cross-validation grouped by physical plate. Each plate has
  one out-of-fold prediction. There is no separate, untouched final test set;
  results are cross-validation estimates, not final certification.
- Seed: 42. Training ran on CUDA. Deterministic settings were enabled, including
  the CUDA CuBLAS workspace setting and deterministic math attention.
- Target scaling: per-channel mean/std fitted only on each fold's training
  plates; those fold scalers are stored in the checkpoints.
- Loss: L1 + 0.1×MSE on fold-standardized targets.
- Optimizer: AdamW, weight decay 1e-4; ResNet18 layer3/layer4 trained at 0.05×
  the main learning rate; earlier ResNet layers frozen.
- Schedule: ReduceLROnPlateau; 30-epoch maximum; early stopping after 8
  validation epochs without improvement; gradient clipping at 1.0.
- Augmentation: training-only brightness/contrast jitter and mild Gaussian
  noise; no geometric transforms.
- Baseline A: mean of the fold's training matrices. Baseline B was not run
  because verified material/layup metadata is unavailable.

Best-epoch train/validation losses and their difference (`validation - train`)
were:

| Fold | Best epoch | Train loss | Validation loss | Gap |
|---:|---:|---:|---:|---:|
| 1 | 7 | 0.9384 | 0.7324 | -0.2060 |
| 2 | 28 | 0.3603 | 0.4986 | 0.1383 |
| 3 | 1 | 0.9918 | 1.3675 | 0.3757 |
| 4 | 13 | 0.6938 | 0.6777 | -0.0162 |
| 5 | 1 | 0.9660 | 1.2454 | 0.2794 |

Mean best-fold gap: **0.1143**. The mixed gaps and folds stopping at epoch 1
show instability across the small plate groups; they are not evidence of
generalization.

## Held-out CSV metrics

Values are mean ± population standard deviation over the 20 out-of-fold plates.
MAE, MSE, and RMSE are in the channel's source units; correlation is spatial
Pearson correlation.

| Channel | Metric | Model | Mean-training baseline |
|---|---|---:|---:|
| dB | MAE | 4.6720 ± 1.9036 | 4.6717 ± 1.3067 |
| dB | MSE | 35.2761 ± 30.1481 | 31.4414 ± 24.7667 |
| dB | RMSE | 5.5525 ± 2.1084 | 5.3791 ± 1.5832 |
| dB | Spatial correlation | 0.0670 ± 0.1745 | 0.2279 ± 0.2073 |
| mV | MAE | 3.2447 ± 1.1705 | 3.2467 ± 0.8147 |
| mV | MSE | 14.6540 ± 8.2195 | 13.2916 ± 5.6198 |
| mV | RMSE | 3.6803 ± 1.0533 | 3.5738 ± 0.7205 |
| mV | Spatial correlation | 0.0877 ± 0.1657 | 0.2250 ± 0.1907 |

On per-plate MAE, the model was lower than the baseline on 11/20 dB plates and
10/20 mV plates. Its aggregate dB MAE was effectively tied with baseline, mV
MAE was effectively tied, and its aggregate MSE/RMSE and spatial correlations
were worse in both channels.

## Held-out C-scan image metrics

Metrics compare generated C-scans to the measured reference images, after
extracting the colored plot region. Image MAE is normalized RGB MAE.

| Channel | Metric | Model | Mean-training baseline |
|---|---|---:|---:|
| dB | SSIM | 0.3015 ± 0.2154 | 0.2884 ± 0.1859 |
| dB | Image MAE | 0.3560 ± 0.1666 | 0.3860 ± 0.1945 |
| mV | SSIM | 0.1901 ± 0.1448 | 0.1603 ± 0.1165 |
| mV | Image MAE | 0.4173 ± 0.1596 | 0.4457 ± 0.1481 |

The image scores are modestly better on aggregate, but the signal-value metrics
do not establish reliable prediction, and per-plate C-scan results are mixed.
This is insufficient evidence of a useful surface-to-internal-inspection
relationship.

## Exploratory lower-learning-rate trial

A follow-up run halved the main learning rate from `2e-4` to `1e-4`, keeping the
architecture, seed, and five physical-plate folds unchanged. It used the same
20 plates and folds as the results above, so this is a diagnostic comparison,
not an independent final test. Predictions and checkpoints are isolated under
[the trial output directory](models/checkpoints/composite_cv5_lr1e4_trial/).

| Channel | Metric | Lower-LR model | Mean-training baseline |
|---|---|---:|---:|
| dB | MAE | 4.7338 ± 1.5330 | 4.6717 ± 1.3067 |
| dB | Spatial correlation | 0.0742 ± 0.1777 | 0.2279 ± 0.2073 |
| mV | MAE | 3.3015 ± 0.9224 | 3.2467 ± 0.8147 |
| mV | Spatial correlation | 0.0927 ± 0.1607 | 0.2250 ± 0.1907 |
| dB | C-scan SSIM | 0.2881 ± 0.2152 | 0.2884 ± 0.1859 |
| dB | C-scan image MAE | 0.3850 ± 0.1944 | 0.3860 ± 0.1945 |
| mV | C-scan SSIM | 0.1709 ± 0.1494 | 0.1603 ± 0.1165 |
| mV | C-scan image MAE | 0.4421 ± 0.1463 | 0.4457 ± 0.1481 |

This setting did not improve held-out CSV MAE or spatial correlation over the
mean baseline. The small mV C-scan image-score changes do not offset the worse
signal-value MAE or demonstrate plate-specific prediction. It is not promoted
as the active website checkpoint. Full-precision results and fold splits are
in [the trial training results](models/checkpoints/composite_cv5_lr1e4_trial/training_results.json).

## Per-plate comparison

The table gives held-out signal MAE for the model and mean baseline, plus dB
C-scan SSIM. Displayed values are rounded to four decimals; the full-precision
per-plate dB/mV MAE, MSE, RMSE, spatial correlations, and dB/mV C-scan SSIM/image
MAE values are in [training_results.json](models/checkpoints/composite_cv5_final/training_results.json).

| Plate | dB MAE model | dB MAE baseline | mV MAE model | mV MAE baseline | dB SSIM model | dB SSIM baseline |
|---|---:|---:|---:|---:|---:|---:|
| V1214NC21 | 3.3519 | 3.8383 | 2.3654 | 2.4605 | 0.2904 | 0.2390 |
| V1214NC22 | 3.6186 | 4.1656 | 2.5919 | 2.7392 | 0.3121 | 0.2791 |
| V1214WPM23 | 4.2485 | 4.8067 | 3.3796 | 3.5181 | 0.0203 | 0.0101 |
| V1214YPM13 | 5.5164 | 4.9739 | 4.0355 | 3.9041 | 0.4017 | 0.4054 |
| V1214NC55 | 3.6626 | 4.2775 | 2.1758 | 2.5199 | 0.2448 | 0.4755 |
| V1214WPM22 | 1.3706 | 3.9060 | 1.3181 | 2.6919 | 0.0401 | 0.0251 |
| V1214YPM03 | 7.5150 | 5.3285 | 5.1896 | 4.2961 | 0.4464 | 0.4317 |
| V1214YPM06 | 7.9732 | 5.6136 | 5.3749 | 4.3589 | 0.5274 | 0.5101 |
| V1214NC45 | 3.8572 | 3.2780 | 2.4944 | 2.1352 | 0.6729 | 0.5835 |
| V1214WPM15 | 3.9450 | 4.1386 | 3.1445 | 3.1819 | 0.0083 | 0.0092 |
| V1214WPM20 | 3.5228 | 3.7194 | 2.6686 | 2.7122 | 0.0543 | -0.0007 |
| V1214YPM05 | 5.6670 | 5.4737 | 4.2555 | 4.2186 | 0.3837 | 0.3242 |
| V1214NC11 | 4.4886 | 5.0355 | 3.0900 | 3.4322 | 0.2985 | 0.3243 |
| V1214NC12 | 4.3428 | 5.3249 | 3.2087 | 3.8616 | 0.1804 | 0.2884 |
| V1214WPM17 | 2.9494 | 4.6563 | 1.7730 | 3.1068 | 0.0069 | 0.0123 |
| V1214YPM04 | 5.9637 | 4.2492 | 4.9166 | 3.4807 | 0.0710 | 0.2020 |
| 20V374D2 | 4.4026 | 4.0251 | 2.8320 | 2.4471 | 0.6032 | 0.4828 |
| V1214NC15 | 3.4114 | 3.6848 | 2.9008 | 2.8811 | 0.6193 | 0.4496 |
| V1214NC46 | 3.7594 | 3.4154 | 2.0175 | 1.9343 | 0.5396 | 0.4445 |
| V1214NC48 | 9.8732 | 9.5237 | 5.1627 | 5.0539 | 0.3084 | 0.2723 |

## Ablation and learnability

- **Image-only:** The trained model uses the surface image and an explicit
  unknown-parameter token. With all parameter values unknown, this is
  effectively image-conditioned prediction.
- **Image + parameters:** A separate parameter-conditioned comparison cannot
  be performed because there are no verified, varying material/thickness/layup/
  ply labels.
- **Parameters-only:** Not estimable from this dataset; no parameter-only
  metrics are claimed.
- **Conclusion:** This run does **not** demonstrate a reliable learnable
  relationship from surface images to internal inspection data. The mean
  baseline is as good or better on aggregate signal errors and spatial
  correlation. The 20-plate cross-validation results are preliminary and
  cannot support defect localization or a real-inspection claim.

## Artifacts and example inference

- Fold checkpoints, last checkpoints, per-epoch CSVs, and loss plots:
  `models/checkpoints/composite_cv5_final/fold_*/`
- Full metrics and splits:
  [training_results.json](models/checkpoints/composite_cv5_final/training_results.json)
- Tabular held-out output:
  [per_plate_metrics.csv](models/checkpoints/composite_cv5_final/per_plate_metrics.csv)
- Example held-out surface / predicted dB C-scan / measured dB C-scan:
  [V1214NC21 comparison](outputs/generated_cscan/fold_0_V1214NC21_comparison.png)
- Standalone inference on held-out V1214NC21 using fold 1's best checkpoint:
  [generated CSV](outputs/generated_csv/V1214NC21_inference.csv),
  [generated C-scan](outputs/generated_cscan/V1214NC21_inference.png).
  The generated CSV has 5,500 finite rows on X=0–54 mm and Y=10–109 mm. The
  C-scan module selected the mV channel for this combined-channel CSV.
- Run inference with:

  ```powershell
  python -m backend.model.inference `
    --checkpoint models\checkpoints\composite_cv5_final\fold_0\best.pt `
    --surface-image "path\to\surface.png" `
    --output-csv outputs\generated_csv\prediction.csv `
    --output-cscan outputs\generated_cscan\prediction.png
  ```

The output is a model estimate, not a real inspection. This checkpoint was
trained with unknown metadata; the web form's material/thickness/layup/plies
values are recorded for context but are not consumed by this model.

## Recommended next steps

1. Keep this as an exploratory baseline, not a production or Vercel inference
   checkpoint.
2. Expand toward the stated **200+ independent mapped plates**, preserving
   surface photo, dB/mV grids, reference C-scan, PLY, and verified metadata for
   each physical plate. Resolve ambiguous identities before inclusion.
3. Capture verified material, specimen thickness, layup, and ply count so
   parameter-only and parameter-conditioned ablations become possible.
4. Repeat grouped validation with a final plate-level test set kept untouched
   until model/configuration selection is complete.
5. Reconsider deployment only if the model consistently beats the mean
   baseline on held-out CSV metrics and the relationship is validated on
   independent plates.
