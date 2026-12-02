"""Apply the AI-reviewed corrections to the CIGPose test pre-labels (no human pass was done).

    python src/fix_test_labels.py && python src/review_test.py import --coco data/review/test_fixed_coco.json

Each edit comes from looking at data/review/vis/<id>.jpg for the images flagged by triage_test.py.
Wrong keypoints are removed (v=0, "not labelled") rather than moved, so they are simply not scored;
a non-person / partial body is turned into an ignore region (all keypoints 0).
"""
import json

from common import COCO17_NAMES, ROOT

SRC = ROOT / "data" / "review" / "test_prelabel_coco.json"
DST = ROOT / "data" / "review" / "test_fixed_coco.json"

# (image stem, annotation id in test_prelabel_coco.json) -> keypoints to drop, or "ignore"
EDITS = {
    ("DJ9gEiSJjS", 51): ["left_shoulder", "left_elbow"],          # left arm dragged to the image corner
    ("DJ9gEiSJjS", 50): "ignore",                                  # cropped arm/torso of another person
    ("pinterest_1144195849093131687", 305): ["left_shoulder", "right_hip"],  # both shoulders on one spot; hip under skirt guessed
    ("r6TMZgAfSw", 464): ["left_shoulder", "right_elbow"],          # hidden shoulder stacked on the other; elbow on chair
    ("pinterest_pinterest_836965912022092643", 439): ["right_elbow"],  # point in the image corner, arm not visible
    ("Dk9nIRWZCH", 58): ["left_ankle", "right_ankle"],              # legs are raised (boot top-left), ankles put on a bag
    ("HtmxtdZxeB", 111): ["left_wrist"],                            # wrist under the blanket, guessed at image bottom
}


def main() -> None:
    coco = json.loads(SRC.read_text(encoding="utf-8"))
    stem = {im["id"]: im["stem"] for im in coco["images"]}
    done = set()
    for a in coco["annotations"]:
        key = (stem[a["image_id"]], a["id"])
        if key not in EDITS:
            continue
        drop = COCO17_NAMES if EDITS[key] == "ignore" else EDITS[key]
        for n in drop:
            i = COCO17_NAMES.index(n)
            a["keypoints"][3 * i: 3 * i + 3] = [0.0, 0.0, 0]
        a["num_keypoints"] = sum(1 for v in a["keypoints"][2::3] if v > 0)
        done.add(key)
    missing = set(EDITS) - done
    if missing:
        raise SystemExit(f"edits not applied (pre-label ids changed?): {missing}")
    DST.write_text(json.dumps(coco), encoding="utf-8")
    print(f"{len(done)} annotations edited -> {DST}")


if __name__ == "__main__":
    main()
