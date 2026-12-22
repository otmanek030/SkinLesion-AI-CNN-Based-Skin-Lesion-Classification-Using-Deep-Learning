"""End-to-end smoke test on a tiny SYNTHETIC dataset.

It checks that the code runs and that training, saved models and inference are
consistent. The synthetic images are random noise, so the metrics produced here
mean nothing and are never reported.

    pytest -q tests/
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import config
from src import preprocessing as prep


@pytest.fixture(scope="module")
def fake_project(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    raw = root / "dataset" / "raw" / "images" / "imgs_part_1"
    raw.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows, lesion = [], 0
    for p in range(90):                              # 90 patients
        if p == 45:
            lesion = 0  # like PAD-UFES-20: lesion_id numbers restart, so they repeat across patients
        label = config.CLASS_NAMES[p % config.NUM_CLASSES]
        for _ in range(1 + p % 2):                   # 1-2 lesions per patient
            lesion += 1
            img_id = f"PAT_{p}_{lesion}_{rng.integers(1000)}.png"
            h, w = int(rng.integers(150, 400)), int(rng.integers(150, 400))  # varied sizes
            Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(raw / img_id)
            rows.append({"patient_id": f"PAT_{p}", "lesion_id": lesion, "img_id": img_id,
                         "diagnostic": label, "biopsed": True})
    pd.DataFrame(rows).to_csv(root / "dataset" / "raw" / "metadata.csv", index=False)
    dirs = {"raw": root / "dataset" / "raw", "processed": root / "dataset" / "processed",
            "splits": root / "dataset" / "splits", "models": root / "models", "reports": root / "reports"}
    prep.run_all(dirs["raw"], dirs["processed"], dirs["splits"])
    return dirs


def test_load_and_resize_shape_and_range():
    img = Image.fromarray(np.full((300, 120, 4), 200, dtype=np.uint8), mode="RGBA")
    arr = prep.load_and_resize(img)
    assert arr.shape == (224, 224, 3) and arr.dtype == np.uint8


def test_splits_have_no_patient_leakage(fake_project):
    splits = {s: prep.load_split(s, fake_project["splits"], fake_project["processed"])
              for s in ("train", "val", "test")}
    prep.assert_no_leakage(splits)
    assert sum(len(d) for d in splits.values()) == len(pd.read_csv(fake_project["raw"] / "metadata.csv"))
    assert all(len(d) > 0 for d in splits.values())


def test_leakage_check_uses_patient_lesion_pairs():
    def part(rows):
        return pd.DataFrame(rows, columns=["patient_id", "lesion_id"])

    # Same lesion_id number on two different patients: different lesions, no leakage
    prep.assert_no_leakage({"train": part([("PAT_1", 7)]), "val": part([("PAT_2", 7)])})
    # Same patient in two splits: leakage
    with pytest.raises(AssertionError, match="patient_id"):
        prep.assert_no_leakage({"train": part([("PAT_1", 7)]), "val": part([("PAT_1", 8)])})
    # Same (patient, lesion) in two splits is caught too
    with pytest.raises(AssertionError):
        prep.assert_no_leakage({"train": part([("PAT_3", 1)]), "test": part([("PAT_3", 1)])})


def test_augmentation_only_on_training(fake_project):
    df = prep.load_split("val", fake_project["splits"], fake_project["processed"])
    a = next(iter(prep.make_dataset(df, training=False)))[0].numpy()
    b = next(iter(prep.make_dataset(df, training=False)))[0].numpy()
    np.testing.assert_array_equal(a, b)  # validation pipeline is deterministic
    assert a.min() >= 0 and a.max() <= 255


@pytest.mark.parametrize("model_name", ["custom_cnn", "mobilenetv2"])
def test_train_evaluate_infer_consistency(fake_project, model_name):
    from src.evaluate import evaluate
    from src.inference import Predictor, validate_and_open
    from src.train import train

    model, history = train(model_name, epochs=1, batch_size=16, splits_dir=fake_project["splits"],
                           processed_dir=fake_project["processed"], models_dir=fake_project["models"],
                           reports_dir=fake_project["reports"], weights=None)
    assert (fake_project["models"] / f"{model_name}.keras").exists()
    assert (fake_project["models"] / "class_labels.json").exists()

    metrics = evaluate(model_name, models_dir=fake_project["models"], splits_dir=fake_project["splits"],
                       processed_dir=fake_project["processed"], reports_dir=fake_project["reports"])
    assert 0.0 <= metrics["macro_f1"] <= 1.0

    # Inference on the RAW file must equal the model output on the PROCESSED training image
    test_df = prep.load_split("test", fake_project["splits"], fake_project["processed"])
    stem = test_df["image_stem"].iloc[0]
    raw_path = next(fake_project["raw"].rglob(f"{stem}.png"))
    predictor = Predictor(model_name, models_dir=fake_project["models"])
    pred = predictor.predict(validate_and_open(raw_path.read_bytes(), raw_path.name))
    processed = np.asarray(Image.open(test_df["path"].iloc[0]), dtype=np.float32)[None]
    direct = model.predict(processed, verbose=0)[0]
    np.testing.assert_allclose(list(pred.probabilities.values()), direct, atol=1e-5)
    assert abs(sum(pred.probabilities.values()) - 1.0) < 1e-4


def test_invalid_uploads_rejected():
    from src.inference import InvalidImageError, validate_and_open

    with pytest.raises(InvalidImageError):
        validate_and_open(b"", "a.png")
    with pytest.raises(InvalidImageError):
        validate_and_open(b"not an image", "a.png")
    buf = io.BytesIO()
    Image.new("RGB", (100, 100)).save(buf, format="PNG")
    with pytest.raises(InvalidImageError):
        validate_and_open(buf.getvalue(), "a.gif")
    tiny = io.BytesIO()
    Image.new("RGB", (20, 20)).save(tiny, format="PNG")
    with pytest.raises(InvalidImageError):
        validate_and_open(tiny.getvalue(), "a.png")


def test_class_weights_softened_and_normalised():
    labels = np.array([0] * 80 + [1] * 15 + [2] * 5)
    w = prep.compute_class_weights(labels, power=0.5)
    assert w[2] > w[1] > w[0]                                   # rarer class, larger weight
    assert abs(np.mean([w[int(c)] for c in labels]) - 1.0) < 1e-6  # average weight per image is 1
    full = prep.compute_class_weights(labels, power=1.0)
    assert full[2] / full[0] > w[2] / w[0]                      # power < 1 softens the ratio
    assert all(abs(v - 1.0) < 1e-6 for v in prep.compute_class_weights(labels, power=0.0).values())


def test_drive_cache_roundtrip_gives_same_split(fake_project, tmp_path):
    """A run restored from the cache (224x224 images + metadata only) must build the same split."""
    from src import data_cache

    root = fake_project["raw"].parents[1]
    cache = tmp_path / "drive" / "cache.zip"
    data_cache.save_cache(cache, fake_project["raw"], fake_project["processed"], root)

    new_root = tmp_path / "fresh_session"
    assert data_cache.restore_cache(cache, new_root)
    raw, processed = new_root / "dataset" / "raw", new_root / "dataset" / "processed"
    assert not any(p.suffix == ".png" for p in raw.rglob("*"))  # no original images needed
    meta = prep.load_metadata(raw, image_dir=processed)
    assert prep.verify_dataset(meta)["images"] == len(pd.read_csv(fake_project["raw"] / "metadata.csv"))
    meta = prep.prepare_images(meta, processed)
    splits = prep.split_by_patient(meta)
    for name in ("train", "val", "test"):
        original = pd.read_csv(fake_project["splits"] / f"{name}.csv")
        assert sorted(splits[name]["image_stem"]) == sorted(original["image_stem"])


def test_drive_cache_rejects_missing_or_outdated(tmp_path, monkeypatch):
    import zipfile

    from src import data_cache

    assert not data_cache.restore_cache(tmp_path / "nope.zip", tmp_path)
    bad = tmp_path / "old.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("cache_info.json", '{"cache_version": 1, "img_size": 128}')
        zf.writestr("dataset/raw/metadata.csv", "x")
    assert not data_cache.restore_cache(bad, tmp_path / "out")
    assert not (tmp_path / "out" / "dataset").exists()
