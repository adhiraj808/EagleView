"""Measure the installed model on photos it never saw, and save the numbers for the app.

    python training/evaluate.py              # new model
    python training/evaluate.py --baseline   # also run the old YOLOv3 engine on a sample

Three test sets are used:
  test  held-out photos from the Sohas dataset (weapons and similar handheld objects)
  cctv  elevated security-camera scenes from a source that is not in the training data
  hidden  made-up cluttered scenes with a partly covered weapon in each (see make_hidden.py)
"""

import argparse
import json
import random
import sys
import time
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

import cv2  # noqa: E402

from detector import CLASS_LEVEL, METRICS, Detector  # noqa: E402


def load_split(root, split, names, limit, seed):
    samples = []
    for path in sorted((root / "images" / split).glob("*.jpg")):
        text = (root / "labels" / split / f"{path.stem}.txt").read_text(encoding="utf-8")
        labels = {names[int(line.split()[0])] for line in text.splitlines() if line}
        samples.append((path, any(CLASS_LEVEL.get(label) == "harmful" for label in labels)))
    if limit and len(samples) > limit:
        samples = random.Random(seed).sample(samples, limit)
    return samples


def score(samples, judge):
    """judge(image) -> 'harmful' | 'check' | 'safe'. Counts per photo, not per box."""
    counts = {"harmful": {"harmful": 0, "check": 0, "safe": 0}, "safe": {"harmful": 0, "check": 0, "safe": 0}}
    started = time.perf_counter()
    for path, has_weapon in samples:
        counts["harmful" if has_weapon else "safe"][judge(cv2.imread(str(path)))] += 1
    weapons, clean = sum(counts["harmful"].values()), sum(counts["safe"].values())
    return {
        "photos": len(samples),
        "weapon_photos": weapons,
        "safe_photos": clean,
        "weapons_caught": round(counts["harmful"]["harmful"] / weapons, 4) if weapons else None,
        "weapons_caught_or_flagged": round(1 - counts["harmful"]["safe"] / weapons, 4) if weapons else None,
        "false_alarms": round(counts["safe"]["harmful"] / clean, 4) if clean else None,
        "ms_per_photo": round((time.perf_counter() - started) * 1000 / max(1, len(samples))),
        "counts": counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "training/datasets/eagleview")
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "backend/models/eagleview.pt")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Use at most this many photos per set.")
    parser.add_argument("--baseline-limit", type=int, default=60)
    parser.add_argument("--single-pass", action="store_true", help="Skip the extra zoomed-in tiles.")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    detector = Detector(args.weights)
    detector.load()
    names = detector.model.names

    def judge(image):
        levels = {item["level"] for item in detector.detect(image, thorough=not args.single_pass)[0]}
        return "harmful" if "harmful" in levels else "check" if "check" in levels else "safe"

    report = {"date": date.today().isoformat(), "sets": {}}
    for split, yaml_name in (("test", "data.yaml"), ("cctv", "cctv.yaml"), ("hidden", "hidden.yaml")):
        result = detector.model.val(
            data=str(args.data / yaml_name), split="test", device=detector.device, batch=8, workers=0,
            plots=False, verbose=False, project=str(PROJECT_ROOT / "runs"), name=f"eval_{split}", exist_ok=True,
        )
        entry = score(load_split(args.data, split, names, args.limit, 42), judge)
        entry["map50"] = round(float(result.box.map50), 4)
        entry["map50_95"] = round(float(result.box.map), 4)
        entry["per_class_ap50"] = {
            names[int(index)]: round(float(value), 4) for index, value in zip(result.box.ap_class_index, result.box.ap50)
        }
        report["sets"][split] = entry

    if args.baseline:
        from weapon_detector import WeaponDetector

        old = WeaponDetector()
        cv2.setNumThreads(-1)  # importing ultralytics limits OpenCV to one thread, which is 4x slower here

        def judge_old(image):
            _, labels = old.process_frame(image, draw_boxes=False, profile="image")
            return "harmful" if labels else "safe"

        report["baseline_sample"] = {}
        for split in ("test", "cctv", "hidden"):
            samples = load_split(args.data, split, names, args.baseline_limit, 7)
            report["baseline_sample"][split] = {"old": score(samples, judge_old), "new": score(samples, judge)}

    print(json.dumps(report, indent=2))
    if not args.no_save:
        METRICS.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved to {METRICS}")


if __name__ == "__main__":
    main()
