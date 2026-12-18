# Dataset: PAD-UFES-20

> The images are **not** stored in this repository (size and licence). Each user downloads them from the official source.

## Source and licence

| Item | Value |
|---|---|
| Name | PAD-UFES-20: a skin lesion dataset composed of patient data and clinical images collected from smartphones |
| Official download | https://data.mendeley.com/datasets/zr7vgbcyr2/1 (Mendeley Data, DOI [10.17632/zr7vgbcyr2.1](https://doi.org/10.17632/zr7vgbcyr2.1), version 1, published 7 July 2020) |
| Paper | Pacheco A.G.C. et al., *Data in Brief* 32:106221 (2020), DOI [10.1016/j.dib.2020.106221](https://doi.org/10.1016/j.dib.2020.106221), open access at [PMC7479321](https://pmc.ncbi.nlm.nih.gov/articles/PMC7479321) |
| Licence | CC BY 4.0: free to use and adapt with attribution (cite the paper above) |
| Imaging | Clinical photos taken with various smartphones (PNG); sizes and lighting vary |

## Published figures (from the paper)

| Class | Code | Images | Biopsy-proven |
|---|---|---|---|
| Actinic keratosis | ACK | 730 | 24.4% |
| Basal cell carcinoma | BCC | 845 | 100% |
| Melanoma | MEL | 52 | 100% |
| Melanocytic nevus | NEV | 244 | 24.6% |
| Squamous cell carcinoma | SCC | 192 | 100% |
| Seborrheic keratosis | SEK | 235 | 6.4% |
| **Total** | | **2,298** | 58.4% |

1,373 patients and 1,641 lesions. Note: the 1,641 is the number of distinct `lesion_id` values, but `lesion_id` numbers are **reused across patients** (250 of them belong to two unrelated patients), so the official `metadata.csv` contains 1,891 distinct (`patient_id`, `lesion_id`) pairs. The code always identifies a lesion by that pair. `metadata.csv` has 26 columns, including `patient_id`, `lesion_id`, `img_id`, `biopsed` and the label column `diagnostic`.
These figures are checked automatically against your download by `python -m src.preprocessing verify`; the results of that check on the real files are what the project reports.

## How to install it

**Automatic:** `python -m src.download` downloads `metadata.csv` and the three image archives (about 3.6 GB) through Mendeley's public API, checks each file's SHA-256 hash and extracts them into `dataset/raw/`. On Google Colab, `notebooks/05_colab_training.ipynb` does this for you.

**By hand:**

1. Open https://data.mendeley.com/datasets/zr7vgbcyr2/1 and click **Download All**.
2. Extract the archive (and any nested zip files of image parts) into `dataset/raw/`. Sub-folders are fine: the code searches `dataset/raw/` recursively for `metadata.csv` and every `.png`.
3. From the project root run:

```bash
python -m src.preprocessing all
```

This (1) verifies counts against the paper, (2) writes 224x224 images to `dataset/processed/`, and (3) writes the patient-level split to `dataset/splits/` (`train.csv`, `val.csv`, `test.csv`, `split_summary.json`, `verification.json`).

## Folder roles

| Folder | Content | In git? |
|---|---|---|
| `raw/` | Original download, never modified | No |
| `processed/` | Resized 224x224 PNGs | No |
| `splits/` | Split CSVs and summaries | Yes, so everyone uses the same split |

## Why this dataset (summary of Phase 1)

PAD-UFES-20 was chosen over HAM10000 and the ISIC 2019 challenge data because its smartphone photos match what a user would upload to the app, it has `patient_id` for a strict patient-level split, its CC BY 4.0 licence is the most permissive of the three, and its size is manageable for an academic project. Full comparison: [`docs/phase1_specifications.md`](../docs/phase1_specifications.md).

Known limitations: strong class imbalance (MEL is about 2% of images), labels of ACK, NEV and SEK are mostly not biopsy-confirmed, and image quality varies.
