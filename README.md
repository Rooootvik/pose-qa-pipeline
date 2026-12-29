# pose-qa-pipeline

A small architecture demo of pose auto-labeling with confidence-gated human QA.

**All data here is synthetic.** Two virtual cameras watch a stick figure, with
faults injected on purpose. There is no video, client data or proprietary code,
and no pose detector: detector output is simulated.

## Pipeline

- **Ingestion**: per-frame 2D keypoints and confidences from two views (13 joints).
- **Stereo calibration**: each camera's projection matrix from surveyed 3D-2D
  points (normalized DLT), then triangulation.
- **POV normalization**: hip-centred, torso-scaled, body-aligned coordinates, so
  motion checks do not depend on where the camera or subject is.
- **Two-tier confidence gating**:
  - tier 1, single detection: low detector confidence in either view;
  - tier 2, consistency: reprojection error between views, and temporal jitter.
- **JSON export**: Label Studio tasks with pre-annotations and a reason per
  flagged joint.

## Run

```bash
uv run python -m src.pipeline
uv run python -m unittest discover -s tests -t .
```

The first command rewrites `examples/sample_output.json`.

## How escalation cuts manual QA

Without gating, a reviewer opens every frame and checks every point. With it,
pre-annotations that clear both tiers are accepted, and the reviewer opens only
flagged frames and sees which joint to look at and why.

| Fault | What catches it |
|---|---|
| Occlusion (right wrist, frames 8-11) | low confidence, view disagreement |
| Glitch both cameras agree on (left ankle, frame 20) | jitter only |

On the default synthetic run, **9 of 30 frames** and **9 of 390 keypoints** are
flagged. Five of those frames hold an injected fault. The other four (7, 12, 19,
21) sit next to one: a bad neighbour inflates the midpoint-based jitter score.

These numbers describe this toy sequence only. They are not a measured labor
saving. On real footage, measure both the review rate and the error rate among
auto-accepted points, using a manually audited sample, before trusting the gate.

## Limits

- A detector that is confidently wrong, smoothly, in a way both views agree on,
  passes every check.
- A bad hip or shoulder point shifts the body frame and can flag many joints.
- The first and last frames get no jitter check.
- No lens distortion model and no camera time synchronization.
- Thresholds in `src/gating.py` were chosen for the synthetic data.

## Label Studio

`tasks` in the sample output imports into a project with this labeling config.
The `synthetic://` image URLs are placeholders, so no picture will load.

```xml
<View>
  <Image name="image" value="$image"/>
  <KeyPointLabels name="keypoints" toName="image">
    <Label value="nose"/>
    <Label value="left_shoulder"/><Label value="right_shoulder"/>
    <Label value="left_elbow"/><Label value="right_elbow"/>
    <Label value="left_wrist"/><Label value="right_wrist"/>
    <Label value="left_hip"/><Label value="right_hip"/>
    <Label value="left_knee"/><Label value="right_knee"/>
    <Label value="left_ankle"/><Label value="right_ankle"/>
  </KeyPointLabels>
</View>
```

## Dependencies

- Python 3.10+
- NumPy 1.24+
- [uv](https://docs.astral.sh/uv/) to run the commands above

MIT licensed.
