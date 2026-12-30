# Improving accuracy: patient information, extra data and stronger training

## Result

Same 358 test images (patient-level split) for every row. The final model was chosen on the validation set, then the test set was scored once.

| Model | Accuracy | Macro F1 | ACK | BCC | MEL | NEV | SCC | SEK |
|---|---|---|---|---|---|---|---|---|
| MobileNetV2, photo only (Colab, 22 Dec) | 0.665 | 0.583 | 0.58 | 0.83 | 0.43 | 0.74 | 0.26 | 0.61 |
| MobileNetV2 + patient information | 0.670 | 0.574 | 0.65 | 0.79 | 0.29 | 0.72 | 0.31 | 0.61 |
| EfficientNetB0 + patient information | 0.782 | 0.676 | 0.85 | 0.91 | 0.43 | 0.72 | 0.40 | 0.58 |
| **Ensemble of the two (final)** | **0.793** | **0.690** | 0.84 | 0.92 | 0.43 | 0.77 | 0.37 | 0.64 |
| Ensemble, patient information hidden | 0.735 | 0.640 | 0.73 | 0.88 | 0.43 | 0.77 | 0.34 | 0.55 |

Class columns are recall. Files: [`reports/cloud_run_2026-12-30/`](../reports/cloud_run_2026-12-30/).

How to read it:

- **80% is not clearly reached.** Accuracy is 79.3%, with a 95% interval of 74% to 84% (bootstrap over patients). Validation accuracy of the same model was 76.3%. "Between 75% and 80%" is a fair summary.
- **SCC is still the weak point:** 13 of 35 found (9 before). Of the 22 missed, 12 were called BCC and 10 ACK. ACK is a precursor of SCC, and the two look alike in photos.
- **MEL did not improve: 3 of 7.** With 7 test images, one image is 14 points of recall, so no conclusion about melanoma is possible.
- As a "cancer or not" question (BCC, MEL or SCC against the rest), the final model flags 165 of 186 cancers and wrongly flags 22 of 172 benign or precancerous lesions.
- MobileNetV2 alone hardly gained on the test set although it did on validation (0.744 accuracy). Single runs on sets this small move by several points; only the larger differences mean something.

## What was changed

1. **Patient information as a second input** (`src/metadata.py`): age, body region, and six symptoms (itch, growth, pain, change, bleeding, elevation). It is hidden for 30% of training images so the same model also works on a photo alone.
2. **Extra data** (`src/milk10k.py`): the image networks are first trained on 4,834 clinical close-ups from MILK10k, then on PAD-UFES-20.
3. **Two-stage fine-tuning** (`src/train_fusion.py`): new head first with a frozen backbone, then the top of the backbone at 5e-5.
4. **Class-weighted focal loss** with stronger class weights.
5. **Test-time augmentation:** the prediction is averaged over 8 flips and rotations of the photo.
6. **EfficientNetB0** next to MobileNetV2, and the average of both.

### What each part is worth

A single validation split has 16 SCC and 9 MEL images, too few to compare settings. These figures use 5-fold patient-level cross-validation on train + validation (1,940 images, test set untouched), with a logistic regression on frozen MobileNetV2 features. They compare ingredients and are not final model scores.

| Input | Accuracy | Macro F1 | MEL recall | SCC recall |
|---|---|---|---|---|
| Photo, ImageNet features | 0.604 | 0.500 | 0.33 | 0.13 |
| Photo, features pretrained on MILK10k | 0.650 | 0.538 | 0.37 | 0.12 |
| Patient information only | 0.656 | 0.541 | 0.50 | 0.15 |
| Photo (ImageNet) + patient information | 0.698 | 0.621 | 0.56 | 0.20 |
| Photo (MILK10k) + patient information | 0.729 | 0.651 | 0.62 | 0.17 |

The extra data helps overall and for MEL, but not for SCC. SCC recall moves with the class weights instead:

| Class-weight power | Accuracy | Macro F1 | BCC recall | SCC recall |
|---|---|---|---|---|
| 0 (none) | 0.729 | 0.624 | 0.82 | 0.11 |
| 0.5 (used for the baselines) | 0.715 | 0.633 | 0.75 | 0.24 |
| **0.75 (chosen)** | 0.709 | **0.639** | 0.71 | 0.33 |
| 1.0 | 0.690 | 0.629 | 0.67 | 0.38 |

More SCC found costs BCC recall and accuracy. 0.75 has the best macro F1, the project's main metric. The effect of the focal term and of test-time augmentation was not isolated.

## A data leak in the PAD-UFES-20 metadata

804 of the 2,298 rows have no value for gender, Fitzpatrick type, lesion diameter, family history, smoking and similar fields. All 804 are lesions that were never biopsied, and **none of them is a cancer**. A model given these fields learns "blank means not cancer", which says nothing about the skin. Filling the blanks with a constant keeps the leak.

Measured with the same cross-validation, patient information only (gradient boosting):

| Fields | Accuracy | Macro F1 |
|---|---|---|
| Age, region, symptoms (used here) | 0.605 | 0.491 |
| + one flag "fields are blank" | 0.654 | 0.537 |
| + all fields | 0.698 | 0.568 |

The flag alone adds 5 points. This project therefore leaves those fields out, and `biopsed` too. "UNK" symptom answers are also unevenly distributed (`grew` is UNK for 266 of 845 BCC, 6 of 730 ACK), so UNK is treated as "not reported".

Keep this in mind when comparing with published scores that use all fields. For example, [one paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9577400) reports 0.768 accuracy with metadata in 5-fold cross-validation, and it does not say whether patients were kept in one fold.

## Why MILK10k and not HAM10000 or ISIC 2019

| | PAD-UFES-20 | MILK10k | HAM10000 / ISIC 2019 |
|---|---|---|---|
| Image type | smartphone photo | clinical close-up (each also has a dermoscopic image, not used) | dermoscopic |
| Licence | CC BY 4.0 | CC BY-NC | CC BY-NC |
| Images used | 2,298 | 4,834 | none |
| MEL / SCC | 52 / 192 | 450 / 653 | n/a |

Dermoscopic images are taken through a contact lens with special light and look very different from a phone photo. MILK10k has the same rare classes as ordinary close-ups.

Differences, and how they are handled:

- **Never merged.** MILK10k is a separate pretraining step. It is in no PAD-UFES-20 split and no reported metric, and its classification head is discarded.
- **Labels** are mapped from the detailed diagnosis. Bowen's disease goes to SCC, as in the PAD-UFES-20 paper. Diagnoses without an equivalent (406 of 5,240) are dropped.
- **Framing:** MILK10k lesions are small in a wide photo, so only the central 70% is kept.
- **Balance:** MILK10k is 52% BCC and has only 123 ACK, so it gets its own class weights.
- **Licence:** models pretrained on MILK10k are for non-commercial use. `--no-pretrain` (or `USE_MILK10K = False` in the notebook) trains on PAD-UFES-20 only.

Source: MILK study team, *MILK10k*, ISIC Archive, DOI [10.34970/648456](https://doi.org/10.34970/648456).

## The split is now fixed in git

`StratifiedGroupKFold` gives a different split in different scikit-learn versions: with the same seed, 358 test images with 1.6.1 and 329 with 1.10.0. The split of the December Colab runs is now committed in `dataset/splits/` and reused, so scores stay comparable.

## Reproduce

Colab: run `notebooks/05_colab_training.ipynb`. Locally:

```bash
python -m src.preprocessing all
python -m src.train_fusion --backbone mobilenetv2      # downloads MILK10k the first time (345 MB)
python -m src.train_fusion --backbone efficientnetb0
python -m src.train_fusion --ensemble
python -m src.evaluate --model fusion_ensemble
python -m src.evaluate --model fusion_ensemble --photo-only
```

## What could still help

More SCC and MEL photos from smartphones would help most. Reporting 5-fold cross-validation of the full pipeline would give a more reliable score than one split of 358 images.
