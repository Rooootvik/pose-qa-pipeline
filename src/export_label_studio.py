"""Build Label Studio pre-annotation tasks from one camera view."""

from __future__ import annotations


def to_task(frame: int, image_url: str, size: tuple[int, int],
            joints: tuple[str, ...], pixels, confidence, flags: list[list[str]]) -> dict:
    """One frame -> one task. Flagged joints are listed for the reviewer."""
    width, height = size
    results = [
        {
            "id": f"f{frame}-{name}",
            "type": "keypointlabels",
            "from_name": "keypoints",
            "to_name": "image",
            "original_width": width,
            "original_height": height,
            "value": {
                # Label Studio expects percentages of the image size.
                "x": round(float(u) / width * 100, 3),
                "y": round(float(v) / height * 100, 3),
                "width": 0.5,
                "keypointlabels": [name],
            },
            "score": round(float(score), 3),
        }
        for name, (u, v), score in zip(joints, pixels, confidence)
    ]
    review = {name: why for name, why in zip(joints, flags) if why}
    return {
        "data": {
            "image": image_url,
            "frame": frame,
            "needs_review": bool(review),
            "review_reasons": review,
        },
        "predictions": [{
            "model_version": "synthetic-demo",
            "score": round(float(min(confidence)), 3),
            "result": results,
        }],
    }
