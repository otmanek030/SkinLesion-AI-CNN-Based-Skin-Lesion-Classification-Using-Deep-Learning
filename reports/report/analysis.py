"""Recompute the report's numbers and draw its vector figures.

    python reports/report/analysis.py

Input: ``run_2026-12-22/``, a frozen copy of the Colab results the report
describes (metrics, per-image predictions, training logs, split files). A later
training run overwrites ``reports/metrics/``, so the report keeps its own copy.

Output:
    run_2026-12-22/derived_numbers.json   every number that is not already in the
                                          run's own metric files
    figures/*.svg                         class distribution, pipeline, both
                                          architectures, recall with intervals

Only the Python standard library is used. The script stops if the metrics it
recomputes from the predictions differ from the ones the run saved.
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE / "run_2026-12-22"
FIGURES = HERE / "figures"

CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
NAMES = {
    "ACK": "Actinic keratosis", "BCC": "Basal cell carcinoma", "MEL": "Melanoma",
    "NEV": "Melanocytic nevus", "SCC": "Squamous cell carcinoma", "SEK": "Seborrheic keratosis",
}
MALIGNANT = ["BCC", "MEL", "SCC"]
LOOK_ALIKE = [{"ACK", "BCC", "SCC"}, {"MEL", "NEV", "SEK"}]  # reddish or scaly, brown or black
MODELS = {"mobilenetv2": "MobileNetV2", "custom_cnn": "Custom CNN"}
BOOTSTRAP_RESAMPLES = 2000
SEED = 42


# --------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------
def read_csv(name: str) -> list[dict]:
    with open(RUN / name, newline="") as f:
        return list(csv.DictReader(f))


def read_json(name: str) -> dict:
    return json.loads((RUN / name).read_text())


def metrics(true: list[int], pred: list[int]) -> dict:
    """Overall metrics and per-class recall, averaged over the classes present in ``true``."""
    k = len(CLASSES)
    cm = [[0] * k for _ in range(k)]
    for t, p in zip(true, pred):
        cm[t][p] += 1
    support = [sum(row) for row in cm]
    predicted = [sum(row[j] for row in cm) for j in range(k)]
    f1 = [2 * cm[i][i] / (support[i] + predicted[i]) if support[i] + predicted[i] else 0.0 for i in range(k)]
    present = [i for i in range(k) if support[i]]
    n = len(true)
    return {
        "confusion_matrix": cm,
        "accuracy": sum(cm[i][i] for i in range(k)) / n,
        "balanced_accuracy": sum(cm[i][i] / support[i] for i in present) / len(present),
        "macro_f1": sum(f1[i] for i in present) / len(present),
        "weighted_f1": sum(f1[i] * support[i] for i in present) / n,
    }


def wilson(successes: int, n: int, z: float = 1.959964) -> list[float]:
    """95% Wilson score interval for a proportion (suited to small samples)."""
    p = successes / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    return [max(0.0, (centre - half) / scale), min(1.0, (centre + half) / scale)]


def percentile_interval(values: list[float]) -> list[float]:
    values = sorted(values)
    return [values[round(q * (len(values) - 1))] for q in (0.025, 0.975)]


def bootstrap_by_patient(patients: list[str], true: list[int], preds: dict[str, list[int]]) -> dict:
    """95% intervals from resampling the test *patients* with replacement."""
    images = defaultdict(list)
    for i, patient in enumerate(patients):
        images[patient].append(i)
    ids = list(images)
    rng = random.Random(SEED)
    keys = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1")
    draws = {name: {k: [] for k in keys} for name in (*preds, "difference")}
    for _ in range(BOOTSTRAP_RESAMPLES):
        idx = [i for patient in rng.choices(ids, k=len(ids)) for i in images[patient]]
        t = [true[i] for i in idx]
        m = {name: metrics(t, [p[i] for i in idx]) for name, p in preds.items()}
        for k in keys:
            for name in preds:
                draws[name][k].append(m[name][k])
            draws["difference"][k].append(m["mobilenetv2"][k] - m["custom_cnn"][k])
    return {name: {k: percentile_interval(v) for k, v in d.items()} for name, d in draws.items()}


def split_numbers() -> dict:
    parts = {s: read_csv(f"{s}.csv") for s in ("train", "val", "test")}
    keys = {
        "patients": lambda r: r["patient_id"],
        "lesions": lambda r: (r["patient_id"], r["lesion_id"]),
        "images": lambda r: r["image_stem"],
    }
    out = {s: {k: len({f(r) for r in rows}) for k, f in keys.items()} for s, rows in parts.items()}
    shared = {
        k: sum(len({f(r) for r in parts[a]} & {f(r) for r in parts[b]})
               for a, b in (("train", "val"), ("train", "test"), ("val", "test")))
        for k, f in keys.items()
    }
    if any(shared.values()):
        raise SystemExit(f"Leakage between the splits: {shared}")

    train_counts = Counter(r["diagnostic"] for r in parts["train"])
    n = len(parts["train"])
    raw = {c: math.sqrt(n / (len(CLASSES) * train_counts[c])) for c in CLASSES}
    scale = n / sum(raw[c] * train_counts[c] for c in CLASSES)

    everyone = [r for rows in parts.values() for r in rows]
    per_patient = Counter(r["patient_id"] for r in everyone)
    return {
        "splits": out,
        "shared_between_splits": shared,
        "class_weights": {c: raw[c] * scale for c in CLASSES},
        "images_per_patient": {
            "mean": len(everyone) / len(per_patient), "max": max(per_patient.values()),
            "patients_with_one_image": sum(v == 1 for v in per_patient.values()),
        },
        "distinct_lesion_ids": len({r["lesion_id"] for r in everyone}),
        "test_patients_per_class": {
            c: len({r["patient_id"] for r in parts["test"] if r["diagnostic"] == c}) for c in CLASSES
        },
        "test_lesions_per_class": {
            c: len({keys["lesions"](r) for r in parts["test"] if r["diagnostic"] == c}) for c in CLASSES
        },
    }


def training_numbers(model: str) -> dict:
    rows = read_csv(f"{model}_history.csv")
    val_f1 = [float(r["val_macro_f1"]) for r in rows]
    val_loss = [float(r["val_loss"]) for r in rows]
    best = max(range(len(rows)), key=val_f1.__getitem__)
    return {
        "epochs_run": len(rows),
        "best_epoch_from_0": best,
        "best_val_macro_f1": val_f1[best],
        "train_macro_f1_at_best": float(rows[best]["macro_f1"]),
        "best_val_macro_f1_first_15_epochs": max(val_f1[:15]),
        "lowest_val_loss": min(val_loss),
        "lowest_val_loss_epoch_from_0": val_loss.index(min(val_loss)),
        "last_epoch": {k: float(rows[-1][k]) for k in ("macro_f1", "val_macro_f1", "loss", "val_loss", "learning_rate")},
    }


def prediction_numbers(model: str, rows: list[dict]) -> dict:
    out = {}
    out["recall"] = {}
    for c in CLASSES:
        mine = [r for r in rows if r["true"] == c]
        hits = sum(r["pred"] == c for r in mine)
        out["recall"][c] = {"correct": hits, "images": len(mine), "recall": hits / len(mine),
                            "wilson_95": wilson(hits, len(mine))}
    out["predicted_counts"] = {c: sum(r["pred"] == c for r in rows) for c in CLASSES}

    is_mal = [(r["true"] in MALIGNANT, r["pred"] in MALIGNANT) for r in rows]
    tp, fn = is_mal.count((True, True)), is_mal.count((True, False))
    fp, tn = is_mal.count((False, True)), is_mal.count((False, False))
    out["malignant_vs_not"] = {
        "malignant_predicted_malignant": tp, "malignant_predicted_not": fn,
        "not_predicted_malignant": fp, "not_predicted_not": tn,
        "sensitivity": tp / (tp + fn), "sensitivity_wilson_95": wilson(tp, tp + fn),
        "specificity": tn / (tn + fp), "specificity_wilson_95": wilson(tn, tn + fp),
    }

    errors = [r for r in rows if r["pred"] != r["true"]]
    out["errors"] = {"total": len(errors)}
    for group in LOOK_ALIKE:
        out["errors"]["inside_" + "_".join(sorted(group))] = sum({r["true"], r["pred"]} <= group for r in errors)

    confidence = [max(float(r[c]) for c in CLASSES) for r in rows]
    high = [r for r, q in zip(rows, confidence) if q >= 0.9]
    out["confidence"] = {
        "mean": sum(confidence) / len(rows), "max": max(confidence),
        "at_least_0.9": len(high), "at_least_0.9_wrong": sum(r["pred"] != r["true"] for r in high),
    }
    missed_scc = [r for r in rows if r["true"] == "SCC" and r["pred"] != "SCC"]
    second = [sorted(CLASSES, key=lambda c: -float(r[c]))[1] for r in missed_scc]
    out["missed_scc"] = {"images": len(missed_scc), "scc_was_second_choice": second.count("SCC")}
    out["melanoma_images"] = [
        {"patient_lesion": "_".join(r["image_stem"].split("_")[:3]), "predicted": r["pred"],
         "confidence": float(r[r["pred"]]), "probability_melanoma": float(r["MEL"])}
        for r in rows if r["true"] == "MEL"
    ]
    return out


def derive() -> dict:
    test = {r["image_stem"]: r for r in read_csv("test.csv")}
    predictions = {m: read_csv(f"{m}_test_predictions.csv") for m in MODELS}
    order = [r["image_stem"] for r in predictions["mobilenetv2"]]
    true = [CLASSES.index(test[s]["diagnostic"]) for s in order]
    preds = {}
    for m, rows in predictions.items():
        by_stem = {r["image_stem"]: r for r in rows}
        assert set(by_stem) == set(test) and all(by_stem[s]["true"] == test[s]["diagnostic"] for s in order)
        preds[m] = [CLASSES.index(by_stem[s]["pred"]) for s in order]
        mine, saved = metrics(true, preds[m]), read_json(f"{m}_test_metrics.json")
        assert mine["confusion_matrix"] == saved["confusion_matrix"], m
        for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"):
            assert abs(mine[k] - saved[k]) < 1e-9, (m, k)
    return {
        "data": split_numbers(),
        "training": {m: training_numbers(m) for m in MODELS},
        "test": {m: prediction_numbers(m, rows) for m, rows in predictions.items()},
        "majority_class_accuracy": true.count(CLASSES.index("BCC")) / len(true),
        "bootstrap_95": bootstrap_by_patient([test[s]["patient_id"] for s in order], true, preds),
    }


# --------------------------------------------------------------------------
# Figures (plain SVG, 640 units wide = the text width of the page)
# --------------------------------------------------------------------------
INK, MUTED, RULE, SURFACE = "#191919", "#5c5c5c", "#d9d9d9", "#ffffff"
BLUE, ORANGE = "#257de0", "#f47230"
BLUE_TINT, GREY_TINT = "#e3effc", "#f3f3f2"
LABEL, SMALL = 12.5, 11.5  # font sizes


def text(x, y, s, size=LABEL, anchor="start", color=INK, weight=400) -> str:
    return (f'<text x="{x:g}" y="{y:g}" font-size="{size}" text-anchor="{anchor}" fill="{color}" '
            f'font-weight="{weight}">{escape(s)}</text>')


def rect(x, y, w, h, fill, r=0.0, stroke="none") -> str:
    return f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r:g}" fill="{fill}" stroke="{stroke}"/>'


def line(x1, y1, x2, y2, color=RULE, width=1.0, dash="") -> str:
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{color}" '
            f'stroke-width="{width:g}"{extra}/>')


def arrow(*points) -> str:
    """Polyline with an arrow head at its last point."""
    path = " ".join(f"{x:g},{y:g}" for x, y in points)
    (x0, y0), (x1, y1) = points[-2], points[-1]
    dx, dy = (x1 > x0) - (x1 < x0), (y1 > y0) - (y1 < y0)
    head = [(x1, y1), (x1 - 7 * dx - 3.5 * dy, y1 - 7 * dy - 3.5 * dx), (x1 - 7 * dx + 3.5 * dy, y1 - 7 * dy + 3.5 * dx)]
    tip = " ".join(f"{x:g},{y:g}" for x, y in head)
    return (f'<polyline points="{path}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>'
            f'<polygon points="{tip}" fill="{MUTED}"/>')


def save_svg(name: str, height: int, title: str, body: list[str]) -> None:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 {height}" width="640" height="{height}" '
           f'role="img" font-family="Carlito, Calibri, Arial, sans-serif"><title>{escape(title)}</title>\n'
           f'{rect(0, 0, 640, height, SURFACE)}\n' + "\n".join(body) + "\n</svg>\n")
    (FIGURES / name).write_text(svg, encoding="utf-8")


def bar(x, y, w, h, color) -> str:
    """Horizontal bar: square at the baseline, rounded at the data end."""
    r = min(4, w / 2)
    return (f'<path d="M{x:g},{y:g} h{w - r:g} a{r:g},{r:g} 0 0 1 {r:g},{r:g} v{h - 2 * r:g} '
            f'a{r:g},{r:g} 0 0 1 {-r:g},{r:g} h{-(w - r):g} z" fill="{color}"/>')


def draw_class_distribution() -> None:
    counts = read_json("verification.json")["class_counts"]
    x0, width, step = 238, 350, 29
    body = []
    for i, (c, n) in enumerate(sorted(counts.items(), key=lambda kv: -kv[1])):
        y = 8 + i * step
        body.append(text(x0 - 12, y + 12.5, f"{NAMES[c]} ({c})", anchor="end"))
        w = width * n / max(counts.values())
        body.append(bar(x0, y, w, 17, BLUE))
        body.append(text(x0 + w + 8, y + 12.5, str(n)))
    bottom = 8 + len(counts) * step
    body.append(line(x0, 2, x0, bottom - 6, MUTED))
    save_svg("class_distribution.svg", bottom, "Number of images per class in PAD-UFES-20", body)


def box(x, y, w, h, title, lines, fill=GREY_TINT) -> str:
    out = [rect(x, y, w, h, fill, 5), text(x + 11, y + 20, title, weight=600)]
    out += [text(x + 11, y + 36 + 14.5 * i, s, SMALL, color=MUTED) for i, s in enumerate(lines)]
    return "\n".join(out)


def draw_pipeline(data: dict) -> None:
    s = data["splits"]
    top = [
        ("PAD-UFES-20", ["2,298 images", "1,373 patients"]),
        ("Verification", ["counts compared", "with the data paper"]),
        ("Preprocessing", ["EXIF, RGB, padding,", "resize to 224 × 224"]),
        ("Patient-level split", ["stratified by class,", "grouped by patient"]),
    ]
    body, w, gap = [], 139, 28
    for i, (title, lines) in enumerate(top):
        x = i * (w + gap)
        body.append(box(x, 0, w, 60, title, lines))
        if i:
            body.append(arrow((x - gap + 3, 30), (x - 3, 30)))
    xs, cw = [0, 220, 440], 200
    centres = [x + cw / 2 for x in xs]
    split_x = 3 * (w + gap) + w / 2
    body.append(line(split_x, 60, split_x, 80, MUTED, 1.2))
    body.append(line(centres[0], 80, split_x, 80, MUTED, 1.2))
    subsets = [("Training set", "train"), ("Validation set", "val"), ("Test set", "test")]
    steps = [
        ("Training", ["augmentation, weighted loss,", "custom CNN and MobileNetV2"]),
        ("Model selection", ["early stopping, best checkpoint", "on validation macro F1"]),
        ("Final evaluation", ["overall and per-class metrics,", "confusion matrices"]),
    ]
    for x, cx, (title, key), (step, lines) in zip(xs, centres, subsets, steps):
        body.append(arrow((cx, 80), (cx, 97)))
        body.append(box(x, 100, cw, 46, title, [f"{s[key]['images']:,} images, {s[key]['patients']} patients"], BLUE_TINT))
        body.append(arrow((cx, 146), (cx, 165)))
        body.append(box(x, 168, cw, 60, step, lines))
    for a, b in ((0, 1), (1, 2)):
        body.append(arrow((xs[a] + cw + 2, 198), (xs[b] - 2, 198)))
    body.append(arrow((centres[1], 228), (centres[1], 247)))
    body.append(box(xs[1], 250, cw, 60, "Saved model", ["Keras file that contains", "its own normalisation"]))
    body.append(arrow((xs[1] + cw + 2, 280), (xs[2] - 2, 280)))
    body.append(box(xs[2], 250, cw, 60, "Web prototype", ["same preprocessing function", "as in training"]))
    save_svg("pipeline.svg", 312, "Processing pipeline from the dataset to the web prototype", body)


def draw_custom_cnn() -> None:
    blocks = [("Input", "224 × 224", "3", 150, 9, GREY_TINT), ("Block 1", "112 × 112", "32", 126, 16, BLUE),
              ("Block 2", "56 × 56", "64", 102, 26, BLUE), ("Block 3", "28 × 28", "128", 78, 40, BLUE),
              ("Block 4", "14 × 14", "256", 54, 58, BLUE), ("Global avg.", "pooling", "256", 40, 9, GREY_TINT),
              ("Dense", "ReLU", "128", 30, 9, GREY_TINT), ("Softmax", "one per class", "6", 18, 9, GREY_TINT)]
    body, centre, pitch, mid = [], 38.0, 80.5, 80
    for i, (name, size, channels, h, w, fill) in enumerate(blocks):
        cx = centre + i * pitch
        stroke = "none" if fill == BLUE else "#a8a8a6"
        body.append(rect(cx - w / 2, mid - h / 2, w, h, fill, 2, stroke))
        body.append(text(cx, 176, name, LABEL, "middle", weight=600))
        body.append(text(cx, 191, size, SMALL, "middle", MUTED))
        body.append(text(cx, 205, f"{channels} channels" if i < 5 else f"{channels} values", SMALL, "middle", MUTED))
        if i:
            body.append(arrow((cx - pitch + blocks[i - 1][4] / 2 + 4, mid), (cx - w / 2 - 4, mid)))
    body.append(text(320, 234, "One block = (3 × 3 convolution, batch normalisation, ReLU) twice, then 2 × 2 max pooling",
                     LABEL, "middle"))
    save_svg("custom_cnn_architecture.svg", 242, "Architecture of the custom CNN", body)


def draw_mobilenetv2() -> None:
    parts = [(112, 190, "Base layers 0 to 99", "kept as pretrained"),
             (306, 150, "Base layers 100 to 153", "adapted in stage 2"),
             (460, 180, "New classification head", "avg. pooling, dropout, softmax")]
    body = [text(0, 34, "Image", weight=600), text(0, 49, "224 × 224 × 3,", SMALL, color=MUTED),
            text(0, 63, "scaled to [−1, 1]", SMALL, color=MUTED), arrow((88, 42), (108, 42))]
    for x, w, title, sub in parts:
        body += [rect(x, 12, w, 60, GREY_TINT, 5), text(x + w / 2, 38, title, LABEL, "middle", weight=600),
                 text(x + w / 2, 55, sub, SMALL, "middle", MUTED)]
    body.append(line(112, 84, 456, 84, MUTED))
    body += [line(112, 80, 112, 84, MUTED), line(456, 80, 456, 84, MUTED)]
    body.append(text(284, 99, "MobileNetV2 pretrained on ImageNet", SMALL, "middle", MUTED))
    stages = [("Stage 1", "7,686 trained", (False, False, True)), ("Stage 2", "1,847,302 trained", (False, True, True))]
    for i, (name, params, trained) in enumerate(stages):
        y = 118 + i * 42
        body += [text(0, y + 13, name, weight=600), text(0, y + 28, params, SMALL, color=MUTED)]
        for (x, w, title, _), on in zip(parts, trained):
            body.append(rect(x, y, w, 32, BLUE if on else SURFACE, 5, "none" if on else "#a8a8a6"))
            label = "frozen" if not on else "trained" if title.startswith("New") else "fine-tuned"
            body.append(text(x + w / 2, y + 20, label, SMALL, "middle", "#ffffff" if on else MUTED, 600 if on else 400))
    save_svg("mobilenetv2_architecture.svg", 196, "MobileNetV2 with a new head and the two training stages", body)


def draw_recall(test: dict) -> None:
    x0, x1, step = 210, 520, 40
    px = lambda v: x0 + (x1 - x0) * v
    colours = {"mobilenetv2": BLUE, "custom_cnn": ORANGE}
    groups = [("Malignant", MALIGNANT), ("Not malignant", ["ACK", "NEV", "SEK"])]
    height = 40 + sum(20 + step * len(cs) for _, cs in groups) + 44
    bottom = height - 44
    body = []
    for i, m in enumerate(MODELS):
        x = x0 + i * 120
        body += [f'<circle cx="{x + 5}" cy="10" r="4.5" fill="{colours[m]}"/>', text(x + 15, 14, MODELS[m])]
    body.append(text(640, 14, "Recognised", LABEL, "end", MUTED))
    for tick in (0, 0.25, 0.5, 0.75, 1):
        body.append(line(px(tick), 28, px(tick), bottom, RULE))
        body.append(text(px(tick), bottom + 16, f"{tick:g}", SMALL, "middle", MUTED))
    body.append(text((x0 + x1) / 2, bottom + 34, "Recall on the test set, with 95% Wilson interval", SMALL, "middle", MUTED))
    y = 40
    for label, classes in groups:
        body.append(text(0, y + 6, label, color=MUTED, weight=600))
        y += 20
        for c in classes:
            body.append(text(12, y + 13, f"{NAMES[c]} ({c})"))
            for j, m in enumerate(MODELS):
                r = test[m]["recall"][c]
                yy, (lo, hi) = y + 2 + 15 * j, r["wilson_95"]
                body.append(line(px(lo), yy, px(hi), yy, colours[m], 2))
                body.append(f'<circle cx="{px(r["recall"]):.2f}" cy="{yy}" r="4.5" fill="{colours[m]}" '
                            f'stroke="{SURFACE}" stroke-width="1.5"/>')
                body.append(text(640, yy + 4, f"{r['correct']} of {r['images']}", SMALL, "end"))
            y += step
    save_svg("recall_intervals.svg", height, "Recall per class for both models with 95% intervals", body)


def main() -> None:
    numbers = derive()
    out = RUN / "derived_numbers.json"
    out.write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    draw_class_distribution()
    draw_pipeline(numbers["data"])
    draw_custom_cnn()
    draw_mobilenetv2()
    draw_recall(numbers["test"])
    print(f"Metrics recomputed from the predictions match the saved ones.\nWrote {out} and the SVG figures.")


if __name__ == "__main__":
    main()
