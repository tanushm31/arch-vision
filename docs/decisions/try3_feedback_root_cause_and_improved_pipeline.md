# Try 3 feedback root-cause analysis and improved pipeline

## Scope

This document analyzes `room_001_feedback.txt`. It does not change the active room render. The active `room_model.json` remains the pre-feedback Try 3 geometry; feedback application is an isolated analysis tool only.

## Root causes found

### 1. Opening candidates were promoted from coarse single-image hints

`segment_room_features.py` contains hand-authored normalized polygons for door, window, and blinds categories. `fit_architectural_shell.py` lifts those polygons and immediately creates opening primitives. It assigns a wall by nearest lifted center and does not require multi-view agreement, a real wall-boundary crossing, or an opening-specific geometric test. Blinds are even routed through the same opening loop.

Result: a plausible-looking mask becomes a 3D door/window box even when the source evidence is wrong. The low reprojection wall agreement (`0.4924`) should have blocked this promotion.

### 2. The bookshelf used an old geometry prior as a substitute for evidence

`fit_interior_features.py` uses `--prior-model data/runs/room_001/output_try2/room_model.json`. When a prior exists, it scales the old center and size into the new room dimensions and then clamps it to a wall. This can produce a clean-looking box even when the current photo evidence disagrees. The bookshelf was supported by only one source image in the current evidence pass.

Result: the bookshelf is a prior-driven guess, not a multi-view fit.

### 3. TV and TV panel are coplanar overlapping boxes

The current model gives `tv` and `tv_panel` the same South-wall depth (`y=0.1`) and overlapping extents. The viewer disables depth testing while drawing all features, and the TV panel is drawn after the TV. The panel therefore visually covers the TV.

Result: the TV can exist in JSON but be invisible in the render. This is a renderer/representation problem, not evidence that the TV was absent.

### 4. The TV panel has no layered component representation

The current pipeline emits one `tv_panel` box from a coarse 2D region. It has no backboard, inset overlay, screen, mount, or depth ordering. It cannot represent the two-layer construction described in the review.

### 5. The false ceiling is fit as one percentile box

The shell fitter takes the 5th–95th percentile bounds of all false-ceiling points and creates one tray. It does not extract the outer contour and inner rectangular boundary separately, so an outer tray can be present while the inner panel/recess is absent.

## Frozen improved pipeline

### Step A — Evidence remains evidence

Keep the current source polygons and rejected feedback, but do not create active openings from them. A candidate must remain `candidate` or `review_required` until it passes the structural tests below.

### Step B — Multi-view candidate association

Associate a door/window/bookshelf candidate across the aligned image graph. Require at least two supporting views with compatible wall ID, projected boundary, and 3D location. A single-view candidate may be shown as an overlay but cannot become room geometry.

### Step C — Opening-specific validation

For each candidate, require:

- contact with exactly one fitted wall plane;
- a predominantly vertical boundary and plausible floor/ceiling relation;
- agreement across views after projecting the candidate back to the source images;
- a class-specific cue: door leaf/frame/handle or window/glass/frame evidence;
- no blind-only or dark-rectangle candidate promoted as an opening.

Candidates failing any test stay out of `room_model.openings` and are reported for review.

### Step D — Evidence-bounded feature fitting

Remove unconditional Try 2 prior scaling. A prior can initialize optimization only when current evidence confirms the same instance and the reprojection error improves. Otherwise use a bounded primitive with `review_required` status and do not call it accurate.

### Step E — Parametric layered features

Replace the single TV-panel box with separate components: `tv_panel_backboard`, `tv_panel_inner_overlay`, `tv_screen`, and optional `tv_mount`. Give each a distinct wall-normal offset and explicit parent relationship. Represent the false ceiling as `false_ceiling_outer_tray` plus `false_ceiling_inner_panel` or a ring with an inner boundary.

### Step F — Render acceptance tests

Before accepting a viewer build, run deterministic checks for:

- no active feature outside the shell;
- no coplanar parent/child surfaces when visibility depends on depth;
- TV screen visible from the South preset;
- layered TV-panel components have distinct depth offsets;
- false-ceiling outer and inner boundaries are both represented;
- every active opening has multi-view support and a passing structural score.

## Current decision

The active render is intentionally unchanged after feedback ingestion. The next implementation slice is **evidence gating and root-cause instrumentation**, followed by a new feature-fitting experiment. Do not silently replace the current model with the rejected-feedback model.
