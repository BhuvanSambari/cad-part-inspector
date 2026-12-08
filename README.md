# CAD vs Real — Part Presence, Location & Size Inspector

Working sample for the VizExperts AI Developer Intern assignment.

* **Problem 1:** for every part in the JSON, decide whether it is **present** or **absent** in the real image, and highlight it on both the CAD render and the real image.
* **Problem 2:** for every present part, check whether it is at the **correct location** and has the **correct size** compared with the CAD. This is implemented as working code (below), plus a high-level architecture for a production version.

Classical computer vision only (OpenCV + NumPy). No training data or model downloads are needed.

## Run

Requires Python 3.9+.

```powershell
pip install -r requirements.txt
python run_all.py --data ..\data\AI_sample_CAD     # all 8 test cases -> .\outputs, prints PASS/FAIL per case
```

Single image:

```powershell
python cad_inspector.py --real BG_00_TestImage.png --cad FG_00.png --mask Mask_00_00.bmp --json 0000.json --out outputs
```

Each run writes:
* `<name>_report.png`: CAD render | real image | status table
* `<name>_report.json`: per-part status, scores and reasons

`run_all.py` is also the regression test. It checks every case against its known answer and exits with code 1 if any case fails.

## Files

| File | Purpose |
|---|---|
| `cad_inspector.py` | The inspector (Problem 1 + Problem 2). CLI and `inspect()` function |
| `run_all.py` | Runs all test cases, writes reports, checks expected results |
| `make_synthetic_tests.py` | Builds moved / enlarged / removed-part test images for Problem 2 |
| `outputs/` | Report images and JSON for every case |

## Inputs accepted

* **Images:** any format OpenCV reads (PNG, JPEG, BMP …), any resolution. Processing rescales so the CAD object is ~950 px long, so parameters are independent of camera resolution. A photo at a different resolution than the mask is resized, provided the aspect ratio matches.
* **Mask:** colour or grayscale. The channel holding the stencil ids is detected automatically (the sample uses red).
* **JSON:** the sample format `{"Mask.bmp": [{"Name", "StencilValue"}]}`, a plain list of such entries (key names like `name` / `pixel_value` also work), or a flat `{"part name": value}` map.
* **Bad input:** missing or unreadable files, invalid JSON, or images of a different aspect ratio stop with a clear one-line error message.

Colour legend:

| Colour | Status |
|---|---|
| Green | Present |
| Red | Absent |
| Orange | Misplaced |
| Purple | Wrong size |
| Grey (listed only) | Not visible in this CAD view |

## Data understanding

| File | Meaning |
|---|---|
| `BG_00*.png` | Real photo (`TestImage*` = photo with parts edited out or changed) |
| `FG_00.png` | CAD render from the same camera (pixel-aligned with the photo) |
| `Mask_00_00.bmp` | Stencil mask; **red channel** = `StencilValue` of the part |
| `0000.json` | `Name` ↔ `StencilValue` |

The stencil mask has anti-aliasing specks: each real part is one big region plus scattered pixels. Masks are therefore cleaned by keeping connected components ≥ 20% of the largest. Parts listed in the JSON with almost no visible pixels (hidden behind other geometry) are reported as **NOT VISIBLE**. They cannot be verified from this single view.

## Method — Problem 1 (presence)

The render and the photo differ in colour (blue vs grey paint), lighting and texture, so raw pixel colours are not compared. Two domain-robust cues are combined:

1. **Structure score.** Both images go through CLAHE → Sobel gradient magnitude → blur. The CAD edge map around each part is matched against the real edge map using masked normalised cross-correlation, with a ±6 px tolerance for CAD/photo misregistration. A removed part leaves flat plate behind, so the score drops below 0.65.
2. **Sibling consistency.** Identical parts (e.g. the 5 hex bolts, found by stripping the trailing index from the name) should look alike in the photo. Each part gets a rotation-invariant LBP plus intensity histogram, compared with its siblings. A part far more different than the group's typical spread (ratio > 1.6) is flagged. This catches "something is there, but it is not this part", e.g. TestImage3, where the bolt head was replaced with a texture.

The large host parts (box, side cover) are checked differently: do real edges follow the CAD silhouette outline more than offset outlines (chance level)?

## Method — Problem 2 (location & size), implemented

1. **Group** small parts into assemblies (bolt head + washer) by touching CAD footprints.
2. **Host appearance model.** Learn the local colour of the host plate from photo pixels the CAD labels as host, after removing slow shading. Pixels that deviate (robust z-score > 3) and are not explained by the host's own CAD edges (rims, plate borders) are candidate part pixels.
3. **Rough measure.** Near each assembly's CAD footprint, segment the deviating blob, then take the convex hull's centroid and area.
3b. **Precise outline fit (full resolution).** Take the exact CAD outline of the assembly from the mask and slide and scale it onto the photo. The best pose maximises the colour contrast between a thin band just inside and just outside the outline, with a consistent sign all the way round. Texture inside the part cancels out. The search starts from the rough estimate (±18% position, ±10% scale, always including "same size as CAD"), then refines to sub-pixel. The fitted outline is what the report draws, and the dimensions (diameter in px) come from it.
4. **Self-calibration.** Run the **same** measurement on the CAD render. Comparing photo-measurement with CAD-measurement cancels the method's own biases (shadows, low-contrast washers). If the method can't even recover the part in the clean render, the part is reported "not verifiable".
5. **Remove global misregistration** (median shift over all assemblies), then:
   * residual centre shift > 35% of part diameter → **MISPLACED**
   * size ratio outside [1/1.2, 1.2] → **WRONG_SIZE**
6. **Moved parts.** A part that fails presence at its CAD spot but is found displaced or enlarged nearby is re-checked: CAD structure at the measured pose. If it matches, it becomes MISPLACED / WRONG_SIZE instead of ABSENT. Holes and paint blobs fail this check and stay ABSENT.

## Results

| Test image | Expected (ground truth from pixel diff / visual) | Output |
|---|---|---|
| `BG_00` (complete) | all present | all present ✔ |
| `BG_00_TestImage` | top-right washer 10 + bolt 24 removed | 10, 24 ABSENT ✔ |
| `BG_00_TestImage2` | top-right bolt replaced by another bolt | all present ✔ |
| `BG_00_TestImage3` | top-left bolt head 25 replaced by texture | 25 ABSENT ✔ |
| `TestCase2/BG_00` | top two plate bolts 30, 31 missing (holes visible) | 30, 31 ABSENT ✔ |
| `synthetic_shifted` | top-left bolt+washer moved (+220,+140) px | 7, 25 MISPLACED, measured (+208,+146) px, ≈13 px error ✔ |
| `synthetic_scaled` | centre bolt+washer enlarged ×1.40 | 9, 23 WRONG_SIZE, diameter 350 px vs CAD 264 px (×1.33 after camera-scale normalisation, ×1.39 raw) ✔ |
| `synthetic_missing` | bottom-right bolt+washer removed | 8, 22 ABSENT ✔ |

The synthetic images are made by `make_synthetic_tests.py`: cut a part from the complete photo, inpaint the original spot, then paste it moved or scaled. The provided data has no location or size error cases, so these images exercise Problem 2.

**Robustness check:** all 8 cases were also rerun with every input downscaled to 1/2 and to 1/3 resolution. The verdicts are identical (24/24 pass).

## Limitations (honest)

* Thresholds were tuned on these few images. A production system needs a labelled validation set.
* Single view: parts hidden in the CAD view can't be verified ("not visible"). Parts on a silhouette edge or a different depth plane get looser location accuracy (35% of part size).
* Only parts listed in the JSON are checked. An extra part in the photo that isn't in the CAD is not reported.
* A wrong mask/JSON pair can't always be detected when both use the same stencil values (e.g. 1–32). The part names would then be wrong.
* The fitted outline uses the CAD's outer boundary (washer rim). Bolt-head rotation is arbitrary in reality, so the inner hexagon is not drawn on the photo. Assemblies near the box edge (bottom bolts, inner nut) are not precisely fitted and keep their CAD outline.
* Location and size are measured in pixels relative to part size. Converting to mm needs camera calibration plus the CAD scale (see architecture).
* Assumes the photo is roughly aligned with the CAD render (same viewpoint), as in the provided data.

## Problem 2 — High-level architecture (production version)

```
            ┌────────────────────┐      ┌───────────────────────────┐
 Photo ───► │ 1. Pose estimation │◄──── │ CAD model (mesh + part    │
            │  6-DoF camera pose │      │ tree, nominal dims, tols) │
            │  (PnP on keypoints │      └────────────┬──────────────┘
            │  / edge alignment) │                   │
            └─────────┬──────────┘                   │
                      ▼                              ▼
            ┌───────────────────────────────────────────────┐
            │ 2. Render at estimated pose: RGB, part-ID     │
            │    stencil, depth, normals, edge map          │
            └───────────────────────┬───────────────────────┘
                                    ▼
            ┌───────────────────────────────────────────────┐
            │ 3. Real-image part segmentation               │
            │    instance segmentation (Mask R-CNN / SAM    │
            │    prompted by rendered boxes), trained on    │
            │    synthetic renders + domain randomisation   │
            └───────────────────────┬───────────────────────┘
                                    ▼
            ┌───────────────────────────────────────────────┐
            │ 4. Correspondence: Hungarian matching of      │
            │    rendered parts ↔ detected instances        │
            │    (IoU + class + appearance embedding)       │
            └───────────────────────┬───────────────────────┘
                                    ▼
            ┌───────────────────────────────────────────────┐
            │ 5. Per-part geometry check                    │
            │  • presence: matched? confidence?             │
            │  • location: centroid / 2D-3D offset → mm via │
            │    depth + intrinsics                         │
            │  • dimension: fitted ellipse/polygon or local │
            │    6-DoF part pose refinement → size, angle   │
            │  • compare with CAD nominal ± tolerance       │
            └───────────────────────┬───────────────────────┘
                                    ▼
            ┌───────────────────────────────────────────────┐
            │ 6. Report: overlay, per-part PASS/FAIL with   │
            │    deviations in mm, confidence, audit JSON   │
            └───────────────────────────────────────────────┘
```

Key design points:
* **Calibrated camera and CAD units** let pixel offsets become millimetres. Depth from the render at the estimated pose gives the per-pixel scale.
* **Synthetic training data** comes for free from the CAD: render thousands of views with random materials and lighting so the segmenter bridges the CAD-to-real gap. A few real labelled images are used for fine-tuning.
* **Multi-view capture** (2–4 photos) removes occlusion blind spots ("not visible" parts) and depth ambiguity.
* **Tolerances** come from the CAD metadata per part (e.g. ±2 mm position, ±5% diameter), not one global threshold.
* **Confidence and abstain**: low-confidence parts are routed to human review instead of auto PASS/FAIL.
* The current working sample already implements steps 4–6 in a classical form (CAD-guided segmentation, self-calibration against the render, tolerance check). Steps 1–3 replace the "photo is pre-aligned" assumption and the hand-tuned segmentation.
