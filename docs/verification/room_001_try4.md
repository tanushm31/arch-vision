# Room 001 Try 4 validation

All commands run at the repository root. Run python3 -m unittest discover -s tests -v for fixtures. Inputs are frozen. Generated files stay in data/runs/room_001/output_try4/.

## Step 1 of 10 — pixel mapping

Run `python3 scripts/try4_pixels.py data/runs/room_001`. Inspect pixel_review.html and image_transforms.json. All 18 working hashes matched. Minimum original to transport thumbnail correlation was 0.99998. Maximum transform round-trip error was below 1e-6 pixels. Direct inspection of all saved depth masks against raw arrays confirmed zero placeholders excluded. 3,425,993 valid samples, 229,015 rejected before semantic filtering. Three synthetic tests passed.

Map grids are 392 by 518. The recovered landscape crop removes 149 resized pixels on each side. The fraction of depth-mask boundary pixels within two pixels of Canny edges rose from 0.643 to 0.899 and 0.412 to 0.919 on the landscape views. This checks crop plausibility only. The old processing revision was unavailable. Proceed to independent cross-view checks with estimated transforms. No depth is claimed outside the crop.

## Step 2 of 10 — camera agreement

Run `python3 scripts/try4_cameras.py data/runs/room_001`. Inspect correspondence_review.html and correspondence_report.json. The worst per-camera median ray fit was 1.38 map pixels. Only six views initially formed a connected group. After regularized pose correction the median of pair medians on reserved matches fell from 16.86 to 2.09 map pixels across 32 matchable pairs out of 153. Thirty pairs passed the span, calibration and error limits. Sixteen cameras connected. Exclude views 006 and 012 from plane voting. Keep every image for segmentation.

The matches share the same patch selection and initial alignment. The 005–014 link has only three reserved matches and 11.17 px error, while 008–014 has five and 4.61 px. Visibility of the window in other views still needs testing. Five tests passed including synthetic pose recovery. The combined command succeeded and replaying refinement produced identical camera file bytes. Proceed only to provisional plane discovery. No claim of metric accuracy or reliable per-object alignment.

## Step 3 of 10 — candidate planes

Run `python3 scripts/try4_planes.py data/runs/room_001`. Inspect plane_review.html and plane_candidates.json. Six tests passed including rotated axes, single-view rejection and missing junctions. The fourth angular moment magnitude was 0.732. In alternating groups of eight cameras the largest axis difference from the combined frame was 1.53 degrees. The six strongest offsets repeated within three bins (0.138 relative units) in both groups using shared axes and camera bounds. These are diagnostics on a shared reconstruction.

Visual check of plane_density.png shows competing surfaces along the right and lower edges. Only two of four candidate intersections had any same-view support for both adjacent planes nearby. No corners, footprint, ceiling profile or dimensions accepted. Proceed to full-frame segmentation to distinguish structural surfaces from occluders. Revisit the competing offsets during wall fitting.

## Step 4 of 10 — partial outline review complete

Steps 1–3 used system Python 3.14, NumPy 2.5.3 and OpenCV 5.0.0. Step 4 ran locally on CPU with Python 3.12 and PyTorch 2.8. No hosted inference. The model runner uses the complete uncropped transport frames. The original files retain their original resolution. Reproduce from the repository root with the following commands.

```sh
uv venv --python 3.12 .venv-try4
uv pip install --python .venv-try4/bin/python -r requirements-try4.txt
python3 scripts/try4_weights.py
.venv-try4/bin/python scripts/try4_validate.py data/runs/room_001 --through 3
.venv-try4/bin/python scripts/try4_segment.py data/runs/room_001 semantic --device cpu
.venv-try4/bin/python scripts/try4_segment.py data/runs/room_001 detector --device cpu
.venv-try4/bin/python scripts/try4_segment.py data/runs/room_001 mask --device cpu
python3 scripts/try4_review.py data/runs/room_001
.venv-try4/bin/python scripts/try4_validate.py data/runs/room_001
python3 scripts/try4_checks.py data/runs/room_001 --compare image_013.jpg/doors image_015.jpg/doors image_014.jpg/window image_017.jpg/panel
.venv-try4/bin/python -m unittest discover -s tests -v
```

The last comparison arguments select examples after inference. They have no effect on geometry, category assignment, thresholds, view ranking or model input. Review checks/comparison.jpg first. The four panels show door proposals with horizontally separated boxes, the widest window box and the highest-scoring panel proposal. See segmentation_review.html for all alternatives. It starts with the top box score per group and view. Use Semantic for pixel classes and All instances for additional candidates. A high detector score can correspond to the wrong object. A high SAM score can coincide with a wrong category.

All four JSON contracts passed validation. Ten tests passed. The step 4 environment emitted NumPy matrix multiplication warnings during synthetic camera tests. The native geometry environment ran those checks without warnings. The SAM checkpoint declares a video architecture. The image model loaded with zero missing, unexpected or mismatched keys and recovered two synthetic rectangles of 6,390 and 6,299 pixels against 6,390 and 6,300 expected. Review generation verified hashes, class IDs, shapes, mask areas and one-to-one proposal coverage. The review script passed a Node DOM smoke test across all eight groups and 18 photos. Browser layout was not tested. Visual checks used the rendered contact sheets. The Try 3 viewer and model hashes were unchanged.

### Findings

- All 18 views have semantic maps, per-pixel winning scores and instance evidence. 416 per-view class layers and 632 nonempty SAM masks were recorded. The box threshold was 0.22 and the text threshold was 0.20. Among detector labels, 201 did not exactly match an expected category after normalization. The review groups mixed phrases by prompt vocabulary and preserves each raw string.
- In a 256 by 256 comparison, 128 proposals overlapped a higher-ranked representative by at least 90% IoU, including 115 with differing label strings. This includes synonyms. Candidate counts do not measure accuracy. Both window and door groups have suggestions in all 18 views, including obvious false positives.
- Photo 013 shows a good outer frame with a fragmented leaf and a false detection on a drawer. Photo 015 has separate visible door outlines. Occluded portions remain unknown. Photo 014 has a wide candidate over the blind assembly, partial glass and a competing wardrobe-as-door prediction. The visible surface cannot establish the full concealed aperture. Photo 017 isolates the smaller board around the TV and misses the larger backing. The same area also has a window label. The screen itself received overlapping window and television proposals in 017 and 018. The ceiling candidates merge levels and do not demonstrate tray depth.
- **Initial decision — review required.** Preserve conflicting classes. Do not lift these masks into walls. During development check the visible extent of the window assembly against the actual opening and record unknown parts. Keep confirmed feedback as evaluation data only. Before accepting evidence, separate door leaves, frames, room openings, coverings and cabinet fronts. Test candidate boundaries against surrounding wall evidence, independent views and occlusion. Keep ceiling levels unresolved until supported by independent edges and depth. No new render or manual corrective geometry has been generated.

### Development review of the four comparison panels

The reviewer found the main visible outlines usable in 013, 015, 014 and 017. Minor deviations around wires are acceptable for this purpose. The reviewer confirms one continuous window opening behind the three blinds in 014. This is an evaluation target only. The review covers neither every proposal nor the precise concealed sill or jambs. Feedback is stored in `output_try4/checks/outline_review.json`. Keep it out of inference.

I inspected the comparison sheet and checked the saved full-resolution masks against the semantic maps. In 014 the semantic model labels about 96% of the widest window mask as blinds. In 017 both the window and television proposals cover a region labeled about 73% television. In 018 both are about 94% fireplace. These are pixel fractions, not confidence or accuracy. A vote from the semantic baseline alone would be unreliable.

Recheck from the repository root with the following diagnostic. The proposal numbers select evaluation examples only.

```sh
PYTHONPATH=scripts python3 - <<'PY'
from pathlib import Path
import numpy as np
from try4_review import load_layer, read
out = Path("data/runs/room_001/output_try4")
examples = {"image_014.jpg":[17], "image_017.jpg":[2,11], "image_018.jpg":[1,10]}
for row in read(out/"segmentation_evidence.json")["images"]:
    shape = tuple(reversed(row["transport_wh"]))
    labels = load_layer(out, row["semantic_map"], shape)
    classes = {i["index"]:i["category"] for i in row["items"] if i["kind"]=="Semantic"}
    instances = [i for i in row["items"] if i["kind"]=="Instance"]
    for number in examples.get(row["name"], []):
        item = instances[number-1]
        counts = np.bincount(labels[load_layer(out,item["mask"],shape)>0])
        print(row["name"], number, item["category"], classes[counts.argmax()], round(counts.max()/counts.sum(), 2))
PY
```

**Decision — revise Step 4.** Retain visible contours for validation. Keep conflicting identities unresolved until other views and surrounding surface evidence support their architectural role. No geometry promoted.

### Step 4 development validator — multi-view classification

**Input and purpose.** Compare possible windows, doors and false ceilings to competing labels before any wall fitting. The validator reads verified transforms, camera calibration, the Step 4 evidence and masks, raw alignment points, valid depth, and frozen photos. It checks the four existing contracts. No feedback, QA selections, historical geometry or room-specific constants enter the rules. The camera frame is recovered and scale remains relative.

**Run and inspect** from the repository root.

```sh
.venv-try4/bin/python -m unittest discover -s tests -v
.venv-try4/bin/python -W error scripts/try4_consensus.py data/runs/room_001
python3 scripts/try4_consensus_review.py data/runs/room_001 image_018.jpg/1 image_014.jpg/17 image_008.jpg/7 image_015.jpg/1
```

The last command selects review examples after inference using original proposal numbers. Open `output_try4/consensus_review.html` offline, or inspect `consensus_gallery.jpg` and `consensus_examples.jpg`. Gold marks the selected source mask. Cyan dots are projections, including points where target labels disagree. Cyan boxes compare hardware appearance only. `consensus.json` references one-based instance IDs from the segmentation evidence and stores votes, exclusions, sensitivity and input hashes. All results are diagnostic. Only unambiguous prompt families seed queries. Mixed phrases such as a doorway combined with a window do not seed a query alone. Other proposals remain in the upstream evidence.

**Method.** Collapse near duplicates at 90% mask IoU on the review grid, keeping rival scores. Sample every other depth pixel along each axis and correct points using the recovered camera transform. Compare all ordered pairs of connected cameras. Require forward rays, valid depth in both views, depth disagreement within 6%, return error within eight map pixels, at least 80 samples and 80 distinct target pixels, and at least 18% of sampled valid source support. Target detector votes require 0.55 mask IoU on shared rays. Semantic fractions still describe shared pixels below this threshold. Shared rays do not validate a complete outline. Treat screen and backing separately by checking containment and low mask intersection. Withhold aperture topology and ceiling height changes.

The fallback compares pairs of aligned elongated pulls in original photographs, requiring storage proposals in both views and reciprocal SIFT matches spaced along each pull. This is a style comparison. Individual pulls cannot be identified reliably. During development the initial minimum feature separation of 35% of pull height rejected all pairs. At 25% one pair of photos passed. This sensitivity and the conflicting depth make these storage flags tentative. All thresholds are development heuristics evaluated on this room. No independent generalization result.

**Verification.** All 17 tests passed in the Step 4 environment. Existing synthetic camera tests still emitted numerical warnings. The validator itself ran with warnings treated as errors. Two runs produced byte-identical JSON, HTML and gallery. Node smoke testing matched all 138 cards and filter counts to JSON. No browser layout test. Checked camera attribution and inspected the gallery of all 53 class suggestions plus the four paired examples. The 138 groups include 212 proposals out of 632. They are repeated per-photo regions and can overlap. They do not measure object count or accuracy.

| Candidate family | Multi-view result | Unresolved | Disconnected camera |
| --- | --- | ---: | ---: |
| 45 window | 17 window areas, 5 TV screens, 3 TV backings | 16 | 4 |
| 70 door | 3 door areas, 7 likely storage | 47 | 13 |
| 23 false ceiling | 18 generic ceiling areas, zero profiles | 3 | 2 |

Of 53 suggestions, 35 retained their class after dropping any one other camera's vote while holding poses fixed. These include all 5 screens, 3 backings, 10 window areas, 2 door areas and 15 ceilings. All 7 storage flags rely on one pair. This is a sensitivity check on shared model outputs. It cannot detect systematic misclassification. Of 66 unresolved groups, 43 had conflicting or insufficient class evidence, 18 lacked another visible view and 5 had too few depth samples.

**Visual findings and impact.** The five TV screen groups in 002, 003, 011, 017 and 018 agree visually. Their 20 directed mask comparisons on shared rays range from 0.922 to 0.987 IoU. The detector already scored television above window in all five, so this corroborates an existing alternative. In 018 the semantic baseline called 94.4% of valid sampled pixels fireplace. The smaller backing is distinguished in 011, 017 and 018. The full wall finish remains unknown.

In 014 the wide window proposal has 2,066 of 8,325 valid samples corroborated geometrically in 007. Its best shared mask IoU is 0.381, so only semantic evidence supports the class there. The known continuous opening remains an evaluation answer only. The three door-area suggestions in 011 include fragments of the same doorway. Storage flags in 008 and 014 agree visually with tall shutters. Both principal outlines in 015 remain unresolved despite good alignment because door and storage votes conflict. Ceiling masks still cross levels.

**Decision — revise Step 4.** Keep these class suggestions separate from architectural evidence. Before promotion, test jamb, hinge, handle and floor-transition evidence for passages and independently verify the extent of assemblies. No geometry, inferred apertures, or ceiling profiles were produced.

### Step 4 development pass — rectangular outline hypotheses

**Purpose and inputs.** Test whether ordinary geometric constraints explain partial masks without silently treating occluded areas as observations. Read the Step 4 consensus, verified photos, segmentation, calibrated cameras, raw points and repeatable Step 3 offsets. No feedback files, expected counts, named walls or room-specific positions enter the fitter. Grounding and segmentation are unchanged. All distances use recovered relative scale.

**Run** from the repository root.

```sh
.venv-try4/bin/python -W error scripts/try4_outlines.py data/runs/room_001
python3 scripts/try4_outline_review.py data/runs/room_001 image_014.jpg/17 image_015.jpg/16,1 image_013.jpg/1 image_009.jpg/3 image_017.jpg/c3 image_008.jpg/c3
.venv-try4/bin/python -m unittest discover -s tests -v
```

The second command selects examples after fitting. See `output_try4/outline_review.html` for all proposed outlines, `outline_examples.jpg` for the evaluation sheet and `outline_hypotheses.json` for numeric evidence. The JSON Schema fixes the decision at review required. The output does not modify camera, segmentation, consensus or geometry files.

**Method.** Select a provisional vertical plane by robust distance to points at the mask rim. Fit a rectangle in plane coordinates, keep the observed vertical extent and test a floor-based bottom for door hypotheses. Compare plane rectangles in different cameras before any local line adjustment. A repeated shape needs at least 60% intersection over union and a top difference within 6% of the floor-to-ceiling reference. The floor is a shared assumption, so overlap does not independently verify bottom edges. Keep different heights and competing masks. Project outlines into photos and refine against long lines at the mask boundary. Mint marks nearby parallel segments after masking known foreground categories. Door bases additionally require floor proximity. Amber dashes mark estimates. Blue marks interior line clusters covering at least half the rectified height. These could be blind edges. The two-dimensional corrections do not change the provisional world coordinates.

For ceilings, intersect image lines inside semantic ceiling regions with trial horizontal planes. Seek nested rectangular alternatives with line support on each side. Score circular corners against sharp ones in the photos. Compare fan box tops to the projected regions as a weak diagnostic only. Fit lines independently on alternating connected-camera subsets and evaluate on the opposite subset using projected length near parallel image segments. Both use shared calibration and reference planes.

**Verification.** The runner finished with warnings treated as errors. All 23 tests passed in the Step 4 environment, with the existing numerical warnings in earlier synthetic camera tests. New fixtures include variable divider counts, mismatched heights, perspective, foreground masking, missing ceiling support, circular arcs and a diagnostic-only contract. Reviewed the paired example sheet against the photos. There are 15 door hypotheses (11 repeating shapes) and 7 window hypotheses (2 repeating shapes) in 12 views. Four connected views yielded no eligible opening, two disconnected views abstained. Counts include repeated and partial proposals. Storage-likely candidates are excluded. No unique object count or accuracy estimate is implied.

- Photos 009 and 013 show a plausible matching outer doorway frame at 81.6% overlap and estimated heights 77.5% and 77.4% of the reference gap. In 015, the left and right candidates measure 73.7% and 89.6%. In 016 they measure 73.5% and 89.6%. The outlines repeat, but the base of the taller candidate is mostly obscured. Floor proximity in 015 covers 23% of that base. A rectangle can also fit a storage front.
- The wide proposal in 014 gives two divider candidates without a prescribed count. Its best plane overlap is 39% with 007. The narrower competing two-section proposal reaches 70%. This supports a possible three-section assembly and leaves the full aperture, blind identities, concealed sill and exact divisions unresolved. Some apparent line support along the bottom may come from the headboard.
- The three full-data ceiling proposals are competing fits, not levels. The same outer candidate has 77% parallel line support in 017 and 16% in 008. One training subset found four alternatives with median held-out support about 13–21%. The other found none. No radius beat a sharp corner by the required margin in two views of the same corner. Fan box tops can land inside several alternatives and do not establish attachment or profile.

**Decision — revise Step 4.** Keep the masks, observed boundaries and geometric guesses separate. Do not create openings or tray solids. More work is needed on occlusion, identifying door leaves versus storage, continuity between sections and resolving ceiling edge heights independently. Camera angles for additional capture remain deferred.

### Step 4 — wall-relative ceiling template

**Input and purpose.** The requested design family has a full perimeter, a strip of exposed ceiling and a parallel central panel. This is an explicit template assumption for a diagnostic preview. Dimensions come from a generic search or fallback. No image-specific placements, design proportions from the sketch or review answers enter the search. Inputs are the verified photos, learned ceiling regions, recovered cameras and candidate plane frame via the existing outline loader. The strongest repeatable offset on each side provides a tentative rectangular envelope. Its corners are unverified. Rooms without four repeatable directions cannot use this template as implemented.

**Run and inspect** after the Step 4 consensus command.

```sh
.venv-try4/bin/python -W error scripts/try4_ceiling.py data/runs/room_001
.venv-try4/bin/python -m unittest discover -s tests -v
```

Open `output_try4/ceiling_review.html` offline to switch presets, inspect the 16 supported camera crops or vary the two widths. Manual changes are local preview controls only. The plan rotates the longer span horizontally. See `ceiling_comparison.jpg` for selected high, middle and low paired support views and `ceiling_template.json` for all scores and the selected preview. The two unsupported cameras do not vote.

**Method and impact.** Search 1,470 combinations of uniform perimeter (4–18% of short span), gap (3–16%) and shared projection drop (0–12% of reference height in two-point steps). Project both edges at corresponding cross sections. Measure distance to interior ceiling lines consistent with each vanishing direction. Require separation exceeding twice the 1.2% short-image-side tolerance along both projected normals. Score paired hits at 60% weight and each individual boundary at 20%, with a small-coverage penalty and equal camera weights. Lighting and moulding can give spurious support. No thickness is inferred.

The configurable fallback uses 10% of the short span for each width and a projection plane 5% of the reference height below the top. These are design defaults. Use a fitted preview only when the alternating fits agree within three percentage points per parameter, both test groups show at least 25% paired hits and more than 0.02 score improvement, and each side has at least five paired hits per group. These are development heuristics. A preview never establishes tray presence or alters accepted architecture.

**Results.** All-view search chose 5% perimeter, 12% exposed band, zero projection drop. The two training halves chose 9% / 8% and 5% / 10% respectively, both at the top reference. Their held-out paired hits were 74/204 (36.3%) and 57/198 (28.8%), versus 36/168 (21.4%) and 44/162 (27.2%) for the fallback. Eligible samples differ by projection. These are alignment statistics, not accuracy. One test side had only three paired hits and perimeter estimates differed by four points. Cameras and provisional planes are shared across groups. The full-data fit aligned well in 017 and missed the inner edge in 003. Neither version had separable samples in 014. Visual inspection also showed drift near the corner in 001.

**Verification and decision — revise.** Keep the fallback selected as an approximation. Do not promote the fitted geometry. Square corners and a shared projection plane simplify the preview. Corner rounding, heights, fan attachment and actual exposed area remain uncertain. The offline page loaded in headless Chrome and the comparison sheet was visually checked. All six new tests and the runner passed with warnings treated as errors. All 29 tests passed in the Step 4 environment with existing warnings in earlier synthetic camera tests. No edits to the 3D render.

### Step 4 development gate for wall fitting

**Proceed to Step 5 for wall and floor evidence only.** The reviewer accepted the current ceiling approximation for now and requested wall reconstruction. The four source contracts validated and all 29 tests passed again, with the existing synthetic camera warnings. Use learned wall and floor regions as noisy measurements subject to depth, orientation, image-line and multi-camera checks. Other classes can exclude samples. Keep door, window, storage and ceiling hypotheses out of positive wall votes. No opening, tray, wall placement or physical scale accepted by this review.

## Step 5 of 10 — wall and floor hypotheses

**Purpose and inputs.** Estimate the footprint independently of any old room model. Read the Step 1 transform, original transport archive and raw point maps, recovered Step 2 cameras, Step 3 orientation and Step 4 learned evidence. No filenames, object counts, user review answers, ceiling template or previous shell coordinates determine a wall position. Exclude disconnected cameras, invalid depths and uncertain or conflicting labels. High-scoring instance masks can veto surface samples. They never place a wall.

**Reproduce** from the repository root after the Step 4 verification.

```sh
.venv-try4/bin/python -W error scripts/try4_walls.py data/runs/room_001
.venv-try4/bin/python -W error -m unittest discover -s tests -p test_try4_walls.py -v
.venv-try4/bin/python -m unittest discover -s tests
```

Inspect `output_try4/wall_plan.png`, `wall_review.html` and `wall_plan.json`. The browser file works offline. Select a wall, rotate the evidence and compare the projection with individual photos. The lines are overlays through obstructions. The 3D view contains sampled depth and a wireframe for inspection. It does not export inferred surfaces.

**Method.** Use the median of per-camera floor and ceiling levels. Vote for offsets along dominant directions with vertical normals, confidence-filtered masks, and weaker image lines where floor or ceiling meets a wall. Limit votes within camera patches. Search for peaks without a fixed number of walls and retain alternatives. The main envelope uses the strongest eligible plane on each of four orthogonal sides. Missing faces leave the plan open. Local runs separate repeated depth, single-view depth and gaps. Alternative runs need repeated perpendicular return faces at both ends to suggest a recess. Check for floor samples continuing past each candidate. A supported junction requires points on both adjacent planes in a shared camera plus a vertical line covering at least 35% of its projected height. Positions remain relative. Dominant axes, camera estimates and segmentation are shared across four held-out fits.

**Findings.** The candidate envelope spans 4.587 by 5.403 relative units, an aspect of 1.178. Estimated floor and upper reference are -1.754 and 1.177. A position is considered stable when its range across the four training groups is at most one patch width (0.209).

| Candidate | Depth views | Line views | Repeated cells | Offset range | Assessment |
| --- | ---: | ---: | ---: | ---: | --- |
| W1 | 4 | 5 | 100% | 0.365 | Competing position, floor continues beyond it |
| W2 | 6 | 4 | 46% | 0.316 | Sparse and inconsistent |
| W3 | 7 | 6 | 86% | 0.011 | Repeatable |
| W4 | 9 | 9 | 100% | 0.059 | Repeatable with competing local patches |

Cell support may come from points above an opening. No closure or solid-wall inference follows from these percentages. Only the W3–W4 junction passes both checks. W1–W2 has very weak vertical support, W2–W3 has no shared view of both nearby planes, and W4–W1 has 22% vertical support. The strongest competing W1 offset is about 0.35 relative units farther out. The blue continuation could include floor seen through a passage or alignment drift. No competing patch has two verified transverse faces.

**Verification and impact.** All 16 connected photos were withheld once. The median of the per-photo median errors is 0.099 relative units on vertical samples and 21.8 transport pixels on floor/ceiling boundary lines (207,158 samples and 224 candidate segments). This compares against the corresponding axis and side, not a semantic correspondence or an independent survey. Image 007 has a 2.90 relative-unit median surface discrepancy and image 010 has an 89.3 pixel median boundary discrepancy. The largest errors warrant investigation. The local runner and seven new tests passed with warnings promoted to errors. All 36 tests passed, with existing synthetic camera warnings in the full suite. Two runs produced identical JSON and PNG hashes. A headless Chrome smoke test exercised wall selection, layer controls and drawing all 16 camera overlays. Visually checked the plan, a source overlay and the rotatable evidence view. No existing 3D render was modified.

**Decision — revise Step 5.** Keep the partial evidence and compare local wall positions against visibility and depth disagreements. The envelope is a working hypothesis. Do not promote it or move to instance association.

### Step 5 visibility check — compare wall hypotheses by height

**Purpose and inputs.** A repeated offset along a wall can come solely from the strip above a doorway. Inspect the height distribution and distinguish nearer surfaces from contradictions. Use the same Step 5 command and inputs. Open the Wall elevations tab or `wall_elevations.png`. Detailed grid votes and competing positions are saved in `wall_plan.json`.

**Method.** Intersect forward camera rays from valid depth samples with finite candidate planes, skipping shallow grazing angles. Compare the measured surface to the intersection along the normal with tolerance 0.75 sampling cells. Require a strict majority and at least three measurements per camera and grid cell. A nearer object may hide the proposed wall. Only a compatible surface normal with a clear wall mask can vote for that wall. If one view supports a wall and another sees farther, mark a conflict. Count all elevation cells in the denominator, including unseen ones. Results reuse the fitting observations and are diagnostic. Mask errors and depth drift both affect the rates.

**Observed outcome.** W1 had repeated, uncontradicted wall evidence in 15% of elevation cells and conflicts in 40%. On the disputed interval with 1,764 cells, the alternate plane raised repeated support from 44 to 549 cells and reduced conflicts from 986 to 117. This is a plausible other position, but it could turn bad depth into apparent foreground. The evidence does not show a pair of connecting returns. W2 had just 1% repeated surface support. W3 and W4 had 31% and 41%. The views cannot establish the concealed area behind the foreground objects. The plan and overlays preserve alternatives without creating structural openings.

**Verification and decision — revise Step 5.** Nine wall tests pass with warnings treated as errors, including foreground, deeper-ray and semantic veto fixtures. The full 38 tests pass with the existing camera warnings. Repeated runs produced identical hashes for plan JSON, both PNGs and offline HTML. Checked the elevation view visually and in Chrome. The diagnostic cannot distinguish a wall setback from cross-view depth error here. Keep the footprint open pending a stronger geometric check. No Step 6 instance merge or geometry promotion.

### Step 5 — provisional shell and window context

**Decision — proceed with a rough preview.** The reviewer accepts an approximate reconstruction despite competing offsets. This relaxes the display requirement only. Use the Step 5 command above after generating the Step 4 consensus. Open the 3D estimate in `wall_review.html` to rotate the cutaway and inspect tentative planes. The viewer fills reference planes for scale and orientation. No construction thickness, solid-wall continuity, concealed opening or new corner is accepted.

**Method.** Check the support wall hypothesis using the exterior band around the union of cross-view window-area masks, with a radius of 4% of the shorter transport dimension. Require valid, unvetoed, wall-classified points with a compatible normal, side and span. Require at least 30 samples for a camera median. Compare the median of camera offsets with each independently fitted wall. This uses existing wall samples and does not count them twice, use blind depth as wall depth, or feed inferred window placement back into the fit. This test checks context, not the location of a concealed frame. The least-supported wall does not change automatically.

**Results.** W1's two local positions differ by 0.348 relative units or 6.44% of the 5.403 reference span. This is a difference between candidates. No survey establishes the error. On W2, seven views provide adjacent wall samples with median 2.301 versus fitted 2.225, a difference of 0.076 (1.66% of 4.587). The full range is 1.933–2.666. The cross-check is mixed. One W1 view alone does not establish window context. Keep both W1 and W2 for the approximate preview with their alternatives. Neither a physical opening nor a setback can be determined from this evidence alone.

**Verification.** The ten wall tests and full room command ran with warnings promoted to errors. The full 39-test suite passed with previously documented camera warnings. The new synthetic test checks that a window-area outlier is reported without changing wall offsets. The four wall positions were unchanged. Visually verified the default cutaway in isolated headless Chrome. No Step 6 associations or accepted geometry exported.

### Step 5 development gate for association

**Proceed to Step 6 for diagnostic association.** The reviewer asked to retain all four candidate walls. The 39 fixtures passed again on resume with existing synthetic camera warnings. The Step 5 plan remains provisional, including alternative offsets, gaps, unsupported corner closures and depth conflicts. Use wall support as a conditional cue for attachment, never as proof of object identity. No measured scale or feature placement accepted.

### Step 6 — cross-camera identity candidates

**Purpose and input.** Associate visible instances before selecting measurements. Retain the Step 5 candidate walls as finite, relative-scale supports, including unstable ones. Use the current transforms, valid raw depths, recovered camera calibration, supported Step 2 feature pairs, full learned masks, Step 4 consensus and outline hypotheses. The run checks the input contracts and source hashes. No feedback, photo assignments, old feature locations, ceiling templates or target count enters matching.

```sh
.venv-try4/bin/python -W error scripts/try4_associate.py data/runs/room_001
.venv-try4/bin/python -W error -m unittest discover -s tests -p 'test_try4_associate.py'
.venv-try4/bin/python -m unittest discover -s tests
```

**Method.** Retain one primary per highly nested same-family set, preferring a repeated outline. Keep suppressed proposal IDs. Require at least 60 sampled depth pixels. Match within candidate families across connected cameras. Use mutual projection with depth within 6% and return within eight map pixels. Record both directions, visible-mask IoU, contour hits within four map pixels per axis, common wall rectangle overlap, and supported SIFT correspondences inside both masks. These feature matches overlap the calibration data. They are corroboration only.

The usual link needs at least 40 shared samples each way, at least 12% coverage, minimum IoU 0.48 and supporting contour, feature or plane evidence. Partial masks can link via local features. An opening rim can compensate for different mask fill with strong bilateral edges and plane agreement. A clipped mask can join via two mutually linked views with high overlap. Require reciprocal best matches and a score margin of 0.045 over competitors. Exclude incompatible planes, strong visible disagreement and duplicate cameras throughout each chain. Panel labels alone cannot establish a TV backing. A larger nested window outline spanning complementary tracks with a supported divider can suggest a shared assembly. Require at least two other camera rectangles per group with at least 70% of their area inside. Keep this separate from identity links and any geometry.

**Verification and output.** The schema-checked `output_try4/associations.json` records 95 observations from 16 connected photos, 459 comparisons and 81 links. Of the links, 74 passed the standard overlap check, four used multiple corroborating views, two relied on local features and one on the opening rim. Twenty-eight links have at least three matched features. The other comparisons include 223 low-visibility pairs, 116 incompatible planes, 29 visible disagreements and ten weak overlaps. No track crosses an explicit veto or repeats a camera. There are 16 tracks covering 55 observations, 40 singletons and 12 possible splits. Counts refer to observations after filtering, not all objects or all detections. The split list highlights high plane overlap or partial mask agreement between disjoint groups. Six tracks have only two views. Deleting one observation from the link graph can fragment two more. This is a connectivity check on existing links, not independent accuracy validation.

**Decision — review required.** All nine association fixtures and the room run passed with warnings treated as errors. The full 48-test suite passed with the previously recorded synthetic calibration warnings. Tests cover a near tie, duplicate-camera chain, conflicting chain, clipped mask rescue, different frame fill, missing visibility, label ambiguity, divider support, diagnostics and invalid promotions. No observations are accepted for fusion or geometry.

### Step 6 — visual identity and missed-match review

Run `.venv-try4/bin/python -W error scripts/try4_track_review.py data/runs/room_001` after association. Open `output_try4/association_review.html` locally. The report checks the association schema and input hashes and renders the original full-transport masks on contextual crops. Filter by family, compare pair evidence, inspect potential splits and singletons, or save optional QA answers keyed to the exact association file digest. Answers never enter inference. The two image sheets are `association_tracks.jpg` and `association_openings.jpg`.

**Visual inspection of this run only.** I compared all 16 groups and the 12 potential split pairs. No obvious mix of unrelated objects within the groups was visible. Semantic identity, completeness and boundaries remain uncertain. There is no labeled benchmark for precision or recall.

- T001 and T002 are separate dark and wood door candidates on opposite sides of the shelving. All ten pairs in each five-view group link, though four T001 links use corroboration for a clipped view. T003 retains shelving across six views. T014 associates the frame in photos 9 and 13. Its two masks differ substantially inside. Photo 11 and an additional leaf proposal in photo 13 remain unlinked. Do not count these as extra doors.
- T009 and T010 each contain three window-region observations. Photo 14 proposal 17 spans both sets on tentative W2. Three and two other views support the two sides. This agrees with the earlier review answer, which was withheld from inference. The groups have insufficient mutual visibility for a direct link. A separate diagnostic full-transport SIFT check within window masks found no convincing link across groups. Photo 10 remains unmatched. T010 depends on photo 7 for connectivity.
- T005, T006 and T007 follow the TV backing, screen and low cabinet separately over the same five cameras. T013 follows the desk monitor in three other views. T004 and T008 match a wall area and framed picture. Raw panel labels for these two would have been misleading. Both remain unclassified. The TV backing in photo 4 is a likely miss.
- T012 varies from desk base to drawer unit and depends on photo 8. T011 covers only two bed observations, with several further likely misses. T015 and T016 separate two fans in a near-duplicate pair, insufficient for independent depth. Storage masks in photos 8 and 14 overlap on tentative W2 but have no mutually verified depth samples. Chair occlusion and different mask extents leave the wardrobe unresolved.

**Verification and decision.** Repeating both room commands with warnings treated as errors reproduced all four files byte-for-byte. The ten Step 6 tests passed with warnings treated as errors. The full 49-test suite passed with the pre-existing camera warnings. A temporary headless Chrome smoke copy verified all 122 embedded images, family filtering and an in-memory QA export containing only the chosen answer. No reviewer choice was persisted. **Revise Step 6 or explicitly defer ambiguous groups before fusion.** Preserve all four provisional walls. No accepted dimensions, wall cuts, hidden frames or changes to the 3D preview.

### Step 6 handoff to Step 7

**Proceed to diagnostic fusion.** The reviewer elected to retain a continuous window and defer wardrobe reconstruction. The candidate already exists in the association evidence. Preserve its constituent masks and test its extent separately. Exclude ambiguous storage and unsupported identities from fitting. Review answers never determine coordinates or enter ranking. The existing 49 tests passed again with known camera warnings. The association schema, graph and input digests were rechecked. The development decision is recorded separately in `checks/fusion_gate.json`.

### Step 7 — rank sources and fuse in wall coordinates

**Input and purpose.** Use the verified Step 6 associations with the Step 5 coordinate basis, finite wall supports, calibrated transport images, original learned masks, valid depths and recovered cameras. Compare measurements of a feature on the same plane before constructing geometry. Retain shared windows only where a unique assembly spans separate tracks. Use the wider source proposal once in place of the narrower proposal for that camera. Keep the component IDs and alternate outline. No user review file enters the fit.

```sh
.venv-try4/bin/python -W error scripts/try4_fuse.py data/runs/room_001
.venv-try4/bin/python -W error -m unittest discover -s tests -p 'test_try4_fuse.py'
.venv-try4/bin/python -m unittest discover -s tests
```

**Method.** In `output_try4/surface_fusion.json`, each feature has separate ordered source lists. Outline uses side visibility, projected mask boundaries, image gradients, size and completeness. Depth uses valid sample count and the 10th–90th percentile spread along the wall normal. Appearance uses mask area, exposure and Laplacian sharpness. This ranks photo sources only. It creates no texture. Opening depth checks use a narrow exterior band excluding known obstructions. Both doors and windows stay on the reference wall plane. For other features, use the weighted median of visible interior surface offsets to estimate a parallel face. Positive offset points into the room. Neither support nor offset establishes attachment, thickness or hidden surfaces.

Fit robust per-view extents and combine four sides separately by weighted median. Cropped sides abstain. Preserve visible bottom observations alongside the floor constraint for doors. Use the outer extent of the component estimates for a shared window. Keep unsupported corners, raw overflow and divergent views explicit. All coordinates are relative. The first pass showed that nearly identical poses inflated agreement. Reduce the weight of close neighbors and withhold neighbors within 8% of the vertical span and 8 degrees of viewing direction along with each target. Refit the surface offset and edges for each check. Fixed camera calibration, walls and Step 6 group membership still use shared data.

**Verification.** Sample each projected side at 100 positions. Exclude cropped and semantically occluded samples. Require 60 visible samples overall. Report the fraction within 1.5% of the shorter transport dimension of the target mask's external contour. Also record per-side image edge support, visible counts, depth differences and maximum coordinate movement. This is a directional consistency measure, not accuracy, IoU or evidence of the hidden frame. A partial window mask may omit an entire side. A feature can score well on visible fragments. Flag median below 65%, any view below 40%, limited coverage, unstable supports, overflow, excessive spread or movement over 10% of the corresponding dimension. No automatic promotion.

**Results and decision.** Nine estimates cover ten tracks with 42 scored withheld projections. Every estimate selects at least two different cameras across the three tasks. Six tracks lack a supported wall feature or unique wall majority. Forty singletons including storage remain excluded. The two window groups stay one hypothesis. Its broad alternative extends 0.539 relative units beyond the provisional wall. All ten synthetic fusion tests and the room command pass with warnings treated as errors. The full 59-test suite passed with existing synthetic camera warnings. Decision — inspect alternate projections and defer geometry.

### Step 7 — visual check of withheld predictions

Run `.venv-try4/bin/python -W error scripts/try4_fusion_review.py data/runs/room_001` after fusion. Open `output_try4/fusion_review.html` offline. Select a feature on an elevation. Compare its mask, withheld estimate, all-view fit or unmarked crop. The table includes source scores, depth residuals, visible samples, mask hits, nearby image edges and contributing cameras. The optional QA download contains only explicit review choices and the fusion digest. It is excluded from inference. The static `fusion_checks.jpg` samples the low, middle and high scoring views. The elevation screenshot is `fusion_elevations.png`.

**Visual findings.** Compared all 42 projections in both prediction and combined-fit modes. The estimates refer to visible faces or provisional openings. They are not installed dimensions.

| Candidate | Views | Median mask edge hits | Observation |
|---|---:|---:|---|
| TV screen | 5 | 100% | Fits the rectangular display well within tolerance. Cropped edges abstain. |
| Backing | 5 | 97.5% | Distinct larger outline. Estimated face offset 0.086 versus screen 0.159. |
| Wood door | 5 | 78% | Repeats to the left of shelving. Base contact is a floor constraint. |
| Shelving | 6 | 77% | Tends to include some frame. Offset near zero is insufficient to determine its depth. |
| Low cabinet | 5 | 64% | Visible front and top compete. Stool and small objects obscure sections. |
| Dark door | 5 | 62% | Plausible rough placement. Photo 2 has a clipped edge and a conflicting top. |
| Desk monitor | 3 | 48% | Substantial horizontal disagreement. Wall-relative position does not prove attachment. |
| Open doorway | 2 | 44% | Side positions shift with frame and leaf segmentation. |
| Continuous window | 6 | 14% | In the frontal view the combined fit truncates the left blind. The opposite extent is more consistent. |

**Alternatives tested.** Reducing the effect of near duplicates and withholding close neighbors together brought the dark door from 96% to 62% median agreement. Keep the stricter assessment. The window's provisional width is 2.74 relative units versus 3.74 for the wider outline. One edge can move 0.99 units on refitting. Separately lifting opening contours at each training photo's external rim median while retaining the original withheld camera and wall reduced the window median to 12% and the wood door to 64%. Do not adopt this correction. No photos, coordinates or target counts are prescribed in production logic.

**Verification and decision.** All 11 Step 7 tests passed with warnings treated as errors. All 60 tests passed with existing numerical warnings in synthetic calibration. The JSON, HTML and contact sheet reproduced byte-for-byte on rerun. An isolated Chrome smoke copy decoded each crop in all four modes, checked links and verified a single in-memory QA answer with no actual download. Inspected the final elevation page in Chrome. **Revise or explicitly defer disputed extents before Step 8.** Keep one provisional window, the wardrobe deferred, and all four wall estimates unchanged. No new geometry, ceiling profile or appearance asset has been promoted.

### Step 7 handoff to construction

**Proceed to the experimental Step 8 preview.** Retain W1 provisionally, the fused continuous window on W2 and the other existing candidate wall planes. The general handoff command is `.venv-try4/bin/python scripts/try4_handoff.py data/runs/room_001 --provisional-openings`. The switch permits uncertain opening estimates after checking wall containment, side support, floor contact for doors and shared assembly evidence for windows. It does not select a wall, track, coordinate or view. Keep diagnostic inputs unchanged.

The schema-checked `construction_input.json` binds preview decisions to the exact wall and fusion files. Revalidate the decisions against source records before construction. Four estimates are supported and four are provisional, including the cabinet with consistent placement but mixed mask edges. The monitor is deferred because the apparent support is unstable. Unlinked storage stays deferred. The previous 60 tests and three new synthetic gate tests pass. No source review answers enter inference.

### Step 8 — provisional architectural construction

Run the Step 7 handoff, then `.venv-try4/bin/python -W error scripts/try4_construct.py data/runs/room_001`. The construction runner verifies the handoff and resolves only selected fusion records. The schema-checked `construction.json` describes a parent hierarchy with relative XYZ solid bounds, individual cutouts, flags, sources and audit data. The current implementation needs an axis-aligned rectangular envelope hypothesis. Unsupported layouts or overlapping solids stop construction. No closed footprint is asserted.

Each wall is split at opening boundaries. A door touches the floor and its reveal has no threshold. A window has a continuous clear void. Frame width and the floor and wall sections use proportional illustration conventions. No observed evidence establishes wall thickness, concealed frame detail, door leaf pose, glazing or shelving partitions. Attachment blocks connect each measured front face to a support. A display requires exactly one containing backing and must sit farther inward. Shelving is nearly flush because the depth evidence does not establish a cavity.

**Checks.** Verify wall area balance, clear passage, frame placement and section coverage, floor contact, attachment containment, hierarchy, volume intersections and ordering. The first misplaced-frame test passed the wall contact check inappropriately, so the audit now also checks the parent reveal and coverage. Run `.venv-try4/bin/python -W error -m unittest discover -s tests -p test_try4_construction.py` and `.venv-try4/bin/python -m unittest discover -s tests`. All 11 construction and handoff tests and the room run passed with warnings treated as errors. The full 71 tests passed with existing synthetic camera warnings.

**Result and decision.** The 31 solids pass all 465 pair tests. Three door candidates and one continuous window have clear framed openings. Eight frame and attachment contact groups pass. The backing, screen and cabinet fronts are at 0.086, 0.159 and 0.320 relative units inward. The separate Step 4 default tray, recomputed from the current envelope, intersects the shelving. Its drop is unmeasured. Keep it in an isolated study, excluded from the room and its collision totals. Proceed to visual QA only.

### Step 8 — interactive construction review

**Demo.** After the handoff and construction commands, run `.venv-try4/bin/python -W error scripts/try4_construction_review.py data/runs/room_001`. Open `output_try4/construction_review.html` directly. All geometry, code and source crops are embedded. The viewer repeats provenance checks and compares the generated solids against the approved inputs. It uses a software depth buffer for orthographic projection and selection. Colours, ambient shading and display sections are illustrative. Drag to rotate or scroll to zoom. Choose Reverse to see the opposite corner, Plan for a cut at 48% of reference height, or a wall ID for its inside elevation. The uncertainty toggle colors provisional and supported records separately. Selecting an opening or attachment shows its outline source. Toggle between the original crop and the Step 7 combined projection. QA answers export separately and never feed the builder.

**Visual findings.** Both cutaways and the section show the approximate footprint. The screen is in front of the backing and the cabinet is below. The tall narrow face between two openings represents the shelving extent. No internal shelves are resolved. The reverse cutaway shows one continuous opening and the third doorway. The narrower fused window retains the Step 7 disagreement. W1 remains provisional. Door leaves and glass are absent. The wardrobe and desk monitor are deferred. The ceiling study is isolated because its assumed drop intersects the shelving. See `construction_pair.png`, `construction_preview.png` and `construction_reverse.png` for local Chrome captures.

**Verification.** A local headless Chrome smoke copy rendered eight distinct presets, picked each of eight features from its depth-tested wall view, decoded and toggled the embedded source comparisons, exercised attachment, cutaway and uncertainty controls, and checked an in-memory QA export against the construction digest. The plan now cuts below the wall headers to expose the openings. A tampered handoff and changed source digest both fail the new integrity test. All 12 Step 8 tests passed with warnings treated as errors. The full 72-test suite passed with pre-existing camera warnings. Repeating the handoff, construction and viewer commands produced identical SHA-256 digests for all three artifacts. Decision — keep the provisional reconstruction for review. Geometric consistency does not establish measured accuracy. No Step 9 camera validation or Step 10 export claimed.

### Step 8 handoff to camera checks

**Proceed to Step 9.** The reviewer requested comparison against the photographs. Re-ran the construction review command and verified the three hashes in `checks/construction.sha256`. The 72-test suite passed with existing synthetic calibration warnings. Recorded the construction digest separately in `checks/alignment_gate.json`. Hold the solids and camera poses fixed. Exclude the isolated ceiling illustration and any unapproved objects. The visual review does not constitute acceptance for export.

### Step 9 — original-photo reprojection

**Purpose and commands.** Check the frozen Step 8 model through the calibrated perspective cameras. Measure how often its boundaries predict fresh pixel transitions in the original photographs, including cameras outside each feature's fusion group.

```sh
.venv-try4/bin/python -W error scripts/try4_alignment.py data/runs/room_001
.venv-try4/bin/python -W error -m unittest discover -s tests -p test_try4_alignment.py
.venv-try4/bin/python -m unittest discover -s tests
```

**Inputs.** Verify the Step 8 hierarchy and all upstream digests and reproduce construction in memory. Check each original photo hash. Reuse fixed camera poses and original intrinsics with pixel-center scaling for visibility. A near-clipped perspective renderer calculates reciprocal depth for each solid face on the transport grid. Sample visible front-face boundaries of the actual attachment solids and outer frame sections. No door threshold or artificial seams between wall panels are scored. Floor joints use the solid portions of the wall base. Wall tops are reference edges, especially uncertain near a tray. The ceiling study and deferred objects are absent.

**Measurement.** Clip each edge to the image frustum and sample every 0.4% of the short dimension. Report the projected fraction per side. Model depth more than 0.5% nearer blocks a station. Foreground semantic classes provide a separate exclusion. At each remaining point search along the normal in native grayscale pixels, requiring same-polarity contrast of at least 10 gray levels after smoothing at three of five neighboring stations. Use the nearest local peak within 6% of the short dimension. Credit hits within 1% (42.84 original pixels in this evaluation). A missing transition counts against agreement. Median and 90th percentile errors include matches only. Compare with controls displaced by ±3.5% of the short dimension at the same stations, excluding incomplete control bands. Repeated slats and furniture can mimic a boundary. These are newly sampled observations, distinct from the training masks and earlier transport-image line measurements. Cameras, wall fitting and registration still share scene data. Photos outside a feature's fusion set are not an independent dataset.

**Decision rule.** A view needs 25 visible samples for a boundary. Summaries give cameras equal weight using the median view rate. Fewer than two eligible cameras give insufficient coverage. Reject a median below 40% or a median paired control deficit of at least ten percentage points with two or more weak views. Require at least two comparable views for the control test. A rejection in either feature subset survives pooling. Consistency needs at least 65% median agreement, a 20-point advantage over controls and no view below 40%. Features need consistent results both inside and outside their fusion set. Remaining cases are mixed. These are heuristic review thresholds, not survey tolerances. Any rejection blocks the export decision.

**Output and verification.** The schema-checked `camera_alignment.json` records per-side occlusion and coverage, camera results, per-feature failures and separate fit and other-view summaries. The run covered 16 connected originals and skipped two unregistered views. All 57 in-frame feature comparisons were scored, with 1,703 missing edges among 15,342 visible stations. Of 92 in-frame seam comparisons, 67 had sufficient coverage. Across all 20 boundaries, eight were rejected, ten were mixed and two were consistent. The W1 door and W2 window fail. The W3 and W4 floor seams pass. All eight synthetic tests, including clipping, depth ordering, foreground masking, displaced controls and missing matches, passed with warnings treated as errors. All 80 tests passed with existing warnings in synthetic calibration. **Revise before export.** No model or camera adjustments were made.

### Step 9 — visual comparison and review decision

Run `.venv-try4/bin/python -W error scripts/try4_alignment_review.py data/runs/room_001` after the measurement command. Open `output_try4/alignment_review.html` offline. Use Edges, Photo, Blend and 3D render. The table opens the lowest-scoring photo for each boundary. A separate QA download is for evaluation only. Original-resolution measurements are shown over reduced images. The perspective render uses neutral opaque faces and dark background where no modeled surface is hit. It cannot show the unmodeled furniture or ceiling.

**Visual inspection.** Reviewed all 16 connected views. `alignment_sheet.jpg` shows eligible feature boundaries across these cameras. `alignment_examples.jpg` selects the fitting photo with the most visible feature samples for each wall. This favors coverage, so include the other-view results when reading the examples.

| Boundary | Fit photos | Other photos | Overall median | Result |
|---|---:|---:|---:|---|
| W1 doorway | 75% (2) | 21% (4) | 39% | Reject placement |
| W2 continuous window | 46% (6) | 49% (2) | 49% | Reject placement |
| W3 dark doorway | 78% (5) | 58% (2) | 78% | Mixed |
| W3 wood doorway | 92% (5) | 45% (2) | 85% | Mixed |
| W3 shelving | 93% (6) | 0% (1) | 93% | Mixed |
| W4 backing | 97% (5) | 44% (2) | 95% | Mixed |
| W4 display | 99% (5) | 43% (2) | 98% | Mixed |
| W4 cabinet | 85% (5) | 48% (3) | 79% | Mixed |

The W1 doorway lands well in photo 13 but drifts in photos 3 and 11. In photo 14 the W2 opening cuts through the left blind and the projected top slopes away from the visible edge. Shifted controls outperform the window by 19 percentage points across views. These results question placement and width. They do not establish multiple openings. TV and backing agree closely in photo 17. Side views expose large errors, including near the shelving in photo 7 and the display in photo 9. High pooled agreement can conceal sparse and contradictory views. The original masks, poses, wall estimates and geometry were left unchanged.

**Verification.** Chrome rendered all four modes for 16 photo and solid image pairs in a preloaded smoke copy. All 20 weakest-view selectors and a separate in-memory review download were checked. Ten alignment tests pass with warnings as errors and the full 82 tests pass with pre-existing synthetic camera warnings. SHA-256 hashes of the JSON, offline page and both sheets matched on rerun. All three prior construction hashes also matched. **Revise Step 9 before export.** Next compare pose and local wall support errors across views before changing feature widths. The present check cannot uniquely identify the cause.

### Step 9.1 — architectural fitting experiment

**Proceed within Step 9.** The reviewer requested a shelf and ceiling experiment. Preserve the rejected camera-alignment decision and frozen Step 8 preview. The 82 tests passed with existing camera warnings. Both checksum files in `output_try4/checks` verified. Fit only candidate assemblies with explicit sources and keep profile defaults separate. Evaluate withheld cameras and compare against simpler alternatives. Do not turn a normalized shape match into evidence of world placement. Step 10 remains blocked.

### Step 9.1 · Bookshelf layout

Run `.venv-try4/bin/python -W error scripts/try4_shelving.py data/runs/room_001` and `.venv-try4/bin/python -W error -m unittest discover -s tests -p 'test_try4_architecture.py'`. Both passed, including three synthetic checks. The command prints the layout and predictions for the verified shelving track. It uses the original photographs, recovered cameras and the existing per-view rectangles. Grouped holdout excludes the test pose and its close neighbors from estimating the internal pattern. The envelope and calibration are shared, so this checks internal detail only.

All six folds found seven horizontal bands and a divider axis. The combined fit places it 64.6% across the rectified face. Seven bays show recurring divider contrast, the top one stays open in the study. Mean contrast support on held-out rectifications was 76.3% vs 47.1% for equally spaced axes with identical counts, gauges and polarity. The fixed Step 7 envelope gave 80.2% vs 47.0%. A local slope and offset search is applied equally to each candidate. It can reward unrelated edges. The score measures band contrast along whole axes, without evaluating every divider endpoint or the outside placement. Board thickness is approximate, outer stock and depth are illustrative. Each solid touches at least two others without overlaps. Retain for review only.

### Step 9.1 · Tray profile and corners

Run `.venv-try4/bin/python -W error scripts/try4_architecture.py data/runs/room_001` to generate `architecture_studies.json`. The verified Step 8 shell, Step 9 hashes, recovered poses and ceiling segmentation define the test. Six synthetic tests passed with warnings treated as errors, including true sharp and rounded turns, occlusion, missing views and invalid nesting.

Each test excludes the camera and neighboring poses when optimizing rim, gap and projection height. Of 16 cameras, 15 have eligible fitted stations. The hypotheses change visibility, so 109/408 paired hits against 77/320 for the default can be misleading. At the same 265 eligible stations the fitted outline wins on the outer boundary (158 vs 131), loses on the inner boundary (85 vs 115), and loses on both together (61 vs 69). The all-view candidate has rim and gap widths of 5% and 12% of short span. Rim varies from 5% to 10% across folds. A zero optimum projection offset cannot establish actual depth.

Compare right angles to six candidate radii of 2–12% of each short side on equal spans, excluding foreshortened and obscured turns. Mean held-out Canny support within 0.5% of short image dimension for predicted arcs vs sharp corners was 33.5% vs 39.5% on the outside of the gap (7 views) and 43.3% vs 42.1% inside (8 views). Both radius choices varied from 2% to 12%. Weak pose agreement and nearby lighting edges limit interpretation. The optional design default uses a 6% radius, the existing 10% rim and 10% gap, and a display drop of 5% of room height. Neither radius nor depth is measured. Retain the existing shelf conflict warning and review the studies separately.

### Step 9.1 · Offline inspection

Run `.venv-try4/bin/python -W error scripts/try4_architecture_review.py data/runs/room_001`. This regenerates the studies and embeds rectifications, ceiling crops, projections and two depth-tested models in `output_try4/architecture_review.html`. The controls switch between source views, frame and full shelving, ceiling template and held-out fit, rounded and sharp turns. Review downloads carry the study digest and are evaluation only.

Visual check of `architecture_preview.png` and the six rectifications showed the repeating tall and shallow compartments. The overlay is slightly offset near the top. All folds suggest the same open upper bay and lower divider segments. Actual joinery and back panels are unresolved. In the ceiling view with the most shared samples the predicted outer edge runs close to the wall junction. Even a visually plausible profile can miss the light recess. Keep the two studies separate as the original default tray conflicts with shelving.

Chrome tested image loading, both overlay controls, all three model switches and QA serialization. `.venv-try4/bin/python -m unittest discover -s tests` passed 88 tests. Existing numerical warnings remain in the synthetic camera tests. The study command passed under `-W error`. Rerunning reproduced the JSON byte-for-byte. Both `shasum -a 256 -c data/runs/room_001/output_try4/checks/construction.sha256` and the corresponding `alignment.sha256` check passed. Decision — revise placement before export. Internal shelf support does not validate the original camera fit. No second room has been evaluated.

### Step 9.2 · Media wall handoff

The reviewer retained the rounded ceiling default. Keep the shelf and tray review intact. Verified construction, alignment and architecture with `shasum -a 256 -c` on the three checksum lists in `output_try4/checks/`. All ten files matched. `.venv-try4/bin/python -m unittest discover -s tests` passed 88 tests with existing synthetic camera warnings. Initial rectifications from verified tracks show partial left and right views, foreground objects and wires. Proceed with visibility-aware image tests. Do not use review labels to fit the new geometry.

### Step 9.2 · TV and cabinet face evidence

Run `.venv-try4/bin/python -W error scripts/try4_media.py data/runs/room_001` and `.venv-try4/bin/python -W error -m unittest discover -s tests -p test_try4_media.py`. Both passed. Five fixtures cover irregular spacing, flat and hidden regions, unsupported completion, a masked display and ambiguity in cabinet association.

Start with the verified construction graph and same-wall, overlapping attachments. Rectify original photos with shared Step 7 front planes, retain crops and exclude detected clutter and display pixels. Contrast on both sides of a straight line helps separate visible seams from silhouettes. Each prediction excludes the test view and close poses. The planes and masks are shared. A match means a qualifying line within 2.5% of the corresponding face span. Controls shift 6.5% either way where visible.

The panel line is 28.2% down the backing. Five of five predictions matched. Three visible vertical cabinet lines at 20.8%, 40.6% and 60.7% of width matched 12 of 12 usable predictions and three were unscored. No shifted controls matched. A possible additional line at 80% is a spacing hypothesis only. Zero of two usable predictions matched and three were unscored. Inspection shows a stool crossing that region. A visible line cannot establish a hinge, drawer, internal shelf or material change. The cabinet front endpoints span about 35–93% of its original envelope from the top. Treat the adjusted height as an estimate, with top plane and mounting still uncertain. Retain the observations for isolated review.

### Step 9.2 · TV surround

Repeat the two media commands above. Seven focused tests passed, including periodic and noise strips and rejection of absent or inconsistent flanks. Using only exposed patches on the supporting wall, the autocorrelation of horizontal intensity profiles after removing their slow variation yielded consistent repeats on four left and three right margins. Held-out spacing differed by a median 4.2% of the local repeat interval. Side extent differed by a median 3.3% of panel width and up to 7.3%. This checks repeatability conditional on wall placement. The scanned upper bound reaches the limit of the wall view. Review visible surface marks only. Do not assign measured depth, material, individual slat count or unseen geometry.

### Step 9.2 · Assembly review

Run `.venv-try4/bin/python -W error scripts/try4_media_review.py data/runs/room_001`. This verifies the construction and alignment sources, checks the versioned `media_studies.json` contract and writes the offline `media_review.html`. Open the file locally to compare held-out projections against the photos. Switch to Step 8 for the old volumes. Separate layers to inspect the order of the screen, panel and wall. Review JSON includes the study digest. The illustration uses schematic colors only.

The first preview left a gap above the cabinet because side texture detection stopped behind foreground objects. Inspection of the lower exposed wall showed the pattern continued. The detector now checks successive bands below the panel, requiring matching periodicity in at least two disjoint windows per band. The final preview shows the marks reaching almost to the cabinet. The residual gap and the underlying support are uncertain. The cabinet front is an approximate envelope using the visible seam endpoints. Its depth still comes from Step 8. Three observed face divisions are shown. The extra division is off by default and appears in amber under Spacing guess. No interior structure is implied.

Chrome displayed all five source views and exercised photo cropping, seam toggles, optional spacing, layer separation, baseline comparison and QA serialization. Inspected `media_preview.png` manually against the rectifications. Nine focused tests passed under `-W error`, including a synthetic JSON fixture, invalid holdout, reversed depth and masked pattern termination. `.venv-try4/bin/python -m unittest discover -s tests` passed all 97 tests with existing numerical warnings in older synthetic camera tests. JSON and HTML reproduced byte-for-byte. All ten construction, alignment and Step 9.1 checksums passed. Extracting the shared orbit renderer preserved the expanded Step 9.1 template exactly.

Decision — retain the TV and cabinet studies for review. The matches test visible seams with shared exterior geometry, so whole-room placement, concealed parts and cross-room generalization remain unverified. Leave Step 10 blocked and the original room reconstruction unchanged.

### Step 9.3 · Generalization and integration handoff

Reviewed the current sources and checked the construction, alignment, architecture and media checksum lists under `output_try4/checks/` with `shasum -a 256 -c`. All 13 matched and `.venv-try4/bin/python -m unittest discover -s tests` passed 97 tests with the known camera warnings. See `docs/decisions/try4_generalization.md`. The next experiment tests the four assemblies with shared cameras. It cannot establish performance on other homes.

### Step 9.3 · Combined geometry

Run `.venv-try4/bin/python -W error scripts/try4_integrate.py data/runs/room_001` and `.venv-try4/bin/python -W error -m unittest discover -s tests -p test_try4_integrate.py`. Verified the study contracts and source hashes and mapped local pieces to their supporting walls. Two synthetic tests passed for both wall axes and signs, cap clearance, unsafe top-bay rejection and rounded loop closure.

The unchanged rounded tray interfered with the original shelving at the top by 0.1181 relative units, or 4.0% of the reference height. In this preview only, the cap meets the underside and the sides terminate there. All seven interior levels and divider placements remain fixed. The nominal shelf depth of 0.2955 differs sharply from the fused face offset of 0.0064. Keep that assumption visible. The cabinet uses the estimated face height and three observed seams. The surround and seams are surface marks. No unconfirmed seam, wardrobe or hidden parts were added. The box audit checked 48 solids, 1,128 pairs, contact and four openings. No overlap or conservative tray clearance risk remains. Tray polygons are checked separately by height. Decision — test against fixed cameras. Keep outside accepted construction.

### Step 9.3 · Fixed camera alignment

Run `.venv-try4/bin/python -W error scripts/try4_integrated_alignment.py data/runs/room_001` after integration. This writes `integrated_alignment.json` and `integrated_thin_check.json` using the same source cameras, native grayscale profiles, foreground rules, 25-station minimum, 1% short-side tolerance and ±3.5% controls as Step 9. The second variant keeps the fused face by compressing the board depths. It cannot establish the actual shelf thickness. Four focused tests passed, including depth occlusion and an open ceiling band.

Median agreement over scored views, with missed edge stations counted as misses, was 58.0% for the shelf outline (7 views) and 89.2% for board centerlines. The corresponding shallow variant scores 92.6% and 92.5%. The single alternate camera is contradictory, with only 3% board agreement at the illustrative depth and 17% at the fused depth. The cabinet outline changes from 78.9% to 86.2% across eight views, though it worsens on some cameras. Cabinet seams score 91.6% across six views. The TV panel and screen retain 94.6% and 98.3% across seven views each. On two views outside fitting the backing scores only about 44–45%. Three scored backing seam views all contributed to fitting. The surround sides score 36.6%, below displaced controls. Reject their exact placement.

The rounded tray scores 42.9% median single-edge agreement across 16 views. This metric differs from the simultaneous paired edge checks in Step 9.1. New detail records have no Step 8 counterparts. Image agreement is conditional on visibility, pose and shared fitting evidence. No whole-room accuracy is implied. Decision — revise. Keep the default ceiling illustrative, expose the failures and do not advance to Step 10.

### Step 9.3 · Integrated review

Run the following from the repository root with the verified studies present.

```sh
.venv-try4/bin/python -W error scripts/try4_integrate.py data/runs/room_001
.venv-try4/bin/python -W error scripts/try4_integrated_review.py data/runs/room_001
.venv-try4/bin/python -m unittest discover -s tests
```

The second command runs both fixed-camera checks and writes `integrated_review.html` and `integrated_cameras.jpg` under `output_try4/`. The offline review supports a cutaway from both sides, plan and underside views, two shelf depths, the Step 8 baseline, a camera blend, visibility-aware error overlays, feature filtering, weakest scored camera and local QA download. Opening camera selection prioritizes fitted feature coverage. The all-camera sheet follows manifest order.

Inspected the cutaway, tray underside and camera pairs. Frontal photographs show the TV assembly well. Oblique views expose major errors, particularly the predicted extent of the surround and screen. The median backing agreement declines from 97.0% across fitting views to 44.3% in the two other views. Detail fit alone cannot establish reliable placement. The shelf cap adjustment keeps the seven interior levels, though the top gap is small. No movable furniture or appearance reconstruction is included.

Chrome exercised all 48 combinations of model and camera, four orbit presets, overlay, filter, weakest case, expansion, blending and review serialization. All 101 tests passed. Older synthetic camera tests still emit numerical warnings. The integrated JSON results reproduced identically and all 13 earlier artifact checksums passed. The shared orbit helper now exposes camera orientation to the cutaway. No earlier generated viewer was overwritten. Decision — revise. Test camera and plane consistency before promoting this model or advancing to Step 10.

### Geometry freeze and unattended-run audit

The reviewer requested a pause on refinement. Pinned the reference implementation at `3ad75f118b42e6848839114a93cc61ef6b795a2a`. The original geometry matched an in-memory reconstruction from the verified studies. Both alignment contracts and their input hashes validated, with 16 connected cameras, two exclusions and the original revise decisions intact. Checked 20 existing construction, alignment, architecture, media and integration artifacts and made a separate local snapshot. Run `shasum -a 256 -c docs/verification/try4_geometry_freeze.sha256` from the repository root. The tracked digest list verifies the snapshot. The generated files, including embedded photos, stay local and are not backed up by Git.

All 101 tests passed via `.venv-try4/bin/python -m unittest discover -s tests` with the known synthetic camera warnings. This was an artifact and code audit. No new photo-only run was performed. The current input paths, Colab handoff and remaining automation work are recorded in [the unattended preview plan](../decisions/try4_unattended_preview.md). Decision — retain this diagnostic geometry as a regression reference. Keep Step 10 acceptance pending.
