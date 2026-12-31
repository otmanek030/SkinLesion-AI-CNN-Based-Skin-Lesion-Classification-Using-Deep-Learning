"""Patient and lesion metadata as a second model input.

PAD-UFES-20 comes with clinical answers for each lesion. This module turns the
usable ones into a fixed-length vector, shared by training and the app.

**Why only 8 of the 21 clinical fields are used.** In the official
``metadata.csv``, 804 rows have no value for gender, Fitzpatrick type, lesion
diameter, family history, smoking, etc. All 804 are lesions that were *never
biopsied*, and none of them is BCC, SCC or MEL. So "this field is blank" tells a
model "not cancer". That is a record-keeping artefact: it raises the test score
and teaches nothing about skin. Filling the blanks with a constant does not
help, since the constant marks the same rows. Those columns are excluded, as is
``biopsed`` itself.

The remaining symptom answers can be "UNK" (unknown). UNK is also unevenly
recorded (``grew`` is UNK for 266 of 845 BCC but 6 of 730 ACK), so UNK is
encoded like "no": the feature means "the patient reported this symptom".
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from src import config

SYMPTOMS = ["itch", "grew", "hurt", "changed", "bleed", "elevation"]
SYMPTOM_QUESTIONS = {
    "itch": "Does it itch?",
    "grew": "Has it grown recently?",
    "hurt": "Does it hurt?",
    "changed": "Has it changed in appearance?",
    "bleed": "Has it bled?",
    "elevation": "Is it raised above the skin?",
}
REGIONS = ["ABDOMEN", "ARM", "BACK", "CHEST", "EAR", "FACE", "FOOT", "FOREARM", "HAND",
           "LIP", "NECK", "NOSE", "SCALP", "THIGH"]

# "provided" is 0 for the all-zero "no metadata" vector. The model sees that
# vector during training (metadata dropout), so it can also run on a photo alone.
FEATURE_NAMES = ["provided", "age"] + SYMPTOMS + [f"region_{r}" for r in REGIONS]
METADATA_DIM = len(FEATURE_NAMES)
EXCLUDED_COLUMNS = ["biopsed", "smoke", "drink", "background_father", "background_mother", "pesticide",
                    "gender", "skin_cancer_history", "cancer_history", "has_piped_water",
                    "has_sewage_system", "fitspatrick", "diameter_1", "diameter_2"]


def empty_vector() -> np.ndarray:
    """The "no metadata available" input."""
    return np.zeros(METADATA_DIM, dtype=np.float32)


def encode(record: Mapping | None) -> np.ndarray:
    """Encode one record with keys ``age``, ``region`` and the six symptoms.

    ``None`` means no metadata at all. An unknown symptom counts as "not
    reported"; an unknown region leaves the region part at zero.
    """
    vec = empty_vector()
    if record is None:
        return vec
    age = float(record["age"])
    if not 0 <= age <= 120:
        raise ValueError(f"age must be between 0 and 120, got {age}")
    vec[0] = 1.0
    vec[1] = age / 100.0
    for i, name in enumerate(SYMPTOMS, start=2):
        vec[i] = float(str(record.get(name)).strip().lower() == "true")
    region = str(record.get("region")).strip().upper()
    if region in REGIONS:
        vec[2 + len(SYMPTOMS) + REGIONS.index(region)] = 1.0
    return vec


def encode_frame(df: pd.DataFrame) -> np.ndarray:
    """Encode every row of a metadata table -> ``(n, METADATA_DIM)`` float32."""
    cols = ["age", "region"] + SYMPTOMS
    return np.stack([encode(r) for r in df[cols].to_dict("records")])


def attach(df: pd.DataFrame, raw_dir: Path = config.RAW_DIR) -> np.ndarray:
    """Metadata matrix for a split CSV, looked up by image id in metadata.csv."""
    from src.preprocessing import find_metadata

    meta = pd.read_csv(find_metadata(raw_dir))
    meta["image_stem"] = meta[config.IMAGE_COLUMN].astype(str).map(lambda s: Path(s).stem)
    meta = meta.drop_duplicates("image_stem").set_index("image_stem")
    missing = set(df["image_stem"]) - set(meta.index)
    if missing:
        raise KeyError(f"{len(missing)} images have no row in metadata.csv, e.g. {sorted(missing)[:3]}")
    return encode_frame(meta.loc[df["image_stem"]])
