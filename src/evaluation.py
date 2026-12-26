"""Shared COCO box metrics for the Manga109 runs."""
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def detections(image_id, boxes, scores, labels, *, floor=0.001):
    for (x1, y1, x2, y2), score, label in zip(boxes, scores, labels):
        if score >= floor and x2 > x1 and y2 > y1:
            yield {
                "image_id": image_id,
                "category_id": (1, 2)[int(label)],
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(score),
            }


def evaluate_coco(annotations, predictions, text_confidence):
    truth = COCO()
    truth.dataset = {
        **annotations,
        "info": annotations.get("info", {}),
        "annotations": [
            {**annotation, "id": index}
            for index, annotation in enumerate(annotations["annotations"], start=1)
        ],
    }
    truth.createIndex()
    if predictions:
        result = truth.loadRes(predictions)
    else:
        result = COCO()
        result.dataset = {**truth.dataset, "annotations": []}
        result.createIndex()

    evaluator = COCOeval(truth, result, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    params = evaluator.params
    matches = total = 0
    for entry in evaluator.evalImgs:
        if entry is None or entry["category_id"] != 2 or entry["aRng"] != params.areaRng[0]:
            continue
        total += sum(not ignored for ignored in entry["gtIgnore"])
        for score, matched, ignored in zip(
            entry["dtScores"], entry["dtMatches"][0], entry["dtIgnore"][0]
        ):
            matches += int(score >= text_confidence and matched > 0 and not ignored)
    return {
        "map50_95": float(evaluator.stats[0]),
        "map50": float(evaluator.stats[1]),
        "recall_text": matches / total if total else None,
    }
