# Home Renovation AI POC — Execution Guide

**Step 3/4 local UI verified. Camera verdict remains revise. Step 4/4 blind evaluation is pending.** Keep the Try 4 Step 9.3 and original Phase C artifacts as frozen references. The new opening and shelf hypotheses remain provisional. Preserve validation and uncertainty rules. Earlier plans and completion claims are historical.

## Try 5 — Unattended room preview

Run the local upload and review UI with `Open ArchVision.command` or `.venv-try4/bin/python scripts/room_ui.py --open`. See docs/verification/try5_ui.md. Keep the UI on the same public function for all rooms. Never use scan names or earlier results to guide inference.

Phase C exposes `from src.reconstruction import reconstruct_room` for a folder of working photos. Test each call in a new workspace with fresh inference. Keep job completion separate from camera validation. Return relative geometry, an offline preview and its diagnostic report. See docs/verification/try5_phase_c.md. Start progress updates with the step number. Hold unseen rooms for Step 4/4.

Phase B starts from a folder of photos alone. Recompute dense alignment and check calibration on independent matches. Keep inputs and results isolated. Leave the frozen geometry and quality gates unchanged. See docs/verification/try5_phase_b.md.

Phase A is a local integration test from working photos and an exact recorded alignment. Start each new job in an isolated run folder. Permit only the frozen input manifest, matching photos, transport images, raw points, confidence and camera metadata. Regenerate all segmentation, associations, geometry and validation. No user descriptions, previously fitted outputs or reviewer decisions are inference inputs. Keep review judgments separate from execution success. Preserve the reference under output_try4/frozen. See docs/decisions/try4_unattended_preview.md and docs/verification/try5_phase_a.md. Keep replay available for regression tests.

### Try 5 findings log

- Step 3/4 final verification — 147 tests and 20 frozen hashes passed. The resumed M4 and CPU replay jobs verified 22 and 21 checkpoints and wrote per-attempt timing and opening reports. Verified 34 attempts across 13 jobs, with cached stages omitted from duration columns. The T4 host spent 110.983 s on CPU camera calibration. Four inference stages totaled 148.374 s on the T4 host and 458.379 s on Mac. GPU occupancy was not measured. See docs/verification/try5_camera_stability.md and docs/ASTRA_HANDOFF.md. Decision revise. No blind room run.

- Step 3/4 exact artifact check — reran association through the integrated reviewer locally against the verified clean M4 and Tesla T4 stage evidence. Each now retains the provisional window from six views. The T4 original and unmodified ZIP remain intact. Chrome shows the runtime disconnected. Updated the clean notebook to pin 7e55ff8. All three offline notebook tests passed.

- Step 3/4 plain openings and observability — repeated plain windows were categorically discarded for lacking two component tracks. Allow a single track with repeatable window outlines across cameras on a unique majority wall and no competing overlap. Keep the normal side, visibility, containment and provisional gates. Added job/openings.json to retain linked opening evidence and reasons separately from placement. job/timings.csv summarizes each attempt alongside the existing per-stage status.json. scripts/try5_reports.py aggregates jobs without double counting cached work. All 147 tests and 20 frozen hashes passed. Plain-frame path tested synthetically only.

- Step 3/4 clean comparison and correction — T4 job try5-180945107561 at 9dcbc2f verified 22 stages in 470.979 s. Mac try5-stable-clean took 594.631 s. Both connected 16 cameras. T4 still omitted the window because a repeated pane suppressed a divided outline matching another view. Prefer the divided outline when it has a geometric peer. Isolated local reprocessing from association onward on each verified job’s own evidence produced three doors and one provisional window, 1,128 clear pairs each, 48.5% Mac and 52.3% T4 window edge agreement, both reject. Twelve association tests passed. No second GPU inference claimed for this last change.

- Step 3/4 local verification — scripts/verify_try5.py verified 22 fresh-alignment checkpoints and 21 T4 replay checkpoints in the two resumed workspaces. Both had three doors, one provisional window and 1,128 checked solid pairs. The independent camera report still rejects the window. One door switched between mixed and reject. Added the controls to docs/verification/try5_camera_stability.md. Started a separate clean Mac job for timing.

- Step 3/4 updated the clean Colab notebook to fetch 9dcbc2f for both camera and window changes. All three notebook adapter checks passed. The calibration-only control uses 96763eb.

- Step 3/4 window assembly — a wide divided outline was nested on Mac but primary on T4 replay. When separate, it must have a matching outline peer, reciprocal shared depth, no veto and a unique component for voting. Both tracks still need at least two other cameras. Omitting the frame from fitting left only one left-edge vote and correctly deferred construction. Counting the corroborated frame once, as for a nested mask, gave [2, 5, 5, 6] side votes in both jobs and one provisional opening. Median withheld mask agreement is only 12.4%. All 144 tests passed and all 20 freeze hashes matched. Independent GPU verification pending.

- Step 3/4 window classification — camera stabilization alone connected 16 views but neither local job assembled the window. A cropped pair had 0.921 visible IoU while the projected strip contained mostly wall. Added a second check for direct glazing in both matched window masks, retaining the screen veto and one vote per camera. Both jobs now recover two component tracks. Only the Mac path finds the nested frame. Eight consensus tests passed.

- Step 3/4 calibration controls — the fresh Mac job and raw T4 replay both connected 16 views. In each archived match set only five of eight distinct points on the fragile link passed 12 px. All fold errors were finite and rotations passed determinant checks. Recorded the ordering intervention, uncertainty and reproducible commands in docs/verification/try5_camera_stability.md. A fresh Colab session confirmed the pinned Git revision.

- Step 3/4 Colab pin — the clean notebook now fetches 96763eb with three-fold camera validation. Preserved the existing FP32 comparison, model revisions, geometry settings and fresh upload path. Three offline notebook checks passed. The original T4 timings predate this change.

- Step 3/4 camera validation — canonicalized and deduplicated correspondence endpoints, scored each withheld once across three fits and refit after scoring. The original Mac and T4 match sets now give 7.42 and 7.62 map pixels on the disputed pair with identical scores under shuffling. Retained gates of 8 distinct correspondences, 60 px span, 12 px median and 2 px intrinsic fit. Replayed T4 alignment connects 16 views. All 141 tests passed with existing numerical warnings. Full geometry checks pending.

- Step 3/4 calibration diagnosis — held the camera estimates, matches and all other pairs fixed. Reordering just one pair flipped Mac held-out error from 5.92 to 33.33 map pixels and T4 from 30.81 to 5.79. Nine records represented eight unique matches. Added isolated raw replay for Try 5 jobs and verified T4 intake through pixel checks. All 23 Try 5 tests passed. No threshold or geometry changes.

- Step 3/4 GPU preparation — see docs/ASTRA_HANDOFF.md. Verified the 22-stage Mac job try5-4a13a75d9587 (627.014 seconds, revise). Packaged only the original 18 working JPEGs after matching every ordered SHA-256. No new inference or geometry changes yet.

- Step 3/4 Colab adapter — notebooks/archvision_colab.ipynb stages just photos, calls the pinned fresh CUDA runner with AMP and TF32 disabled, embeds the reviewer and exports the job. Locally checked all 18 ordered hashes and generated the inline viewer. scripts/compare_try5.py verified two independent Mac jobs with zero relative span and feature rectangle changes. GPU test pending. See docs/verification/try5_colab.md.

- Step 3/4 GPU setup — Chrome allocated a Tesla T4 and verified revision 81bf184. Colab reported private outputs. Added offline checks for a clean notebook, isolated photo staging and correctly scaled diagnostic overlays. All 137 tests and 20 frozen artifact hashes passed with the prior synthetic camera warnings. See docs/ASTRA_HANDOFF.md for restart instructions.

- Step 3/4 T4 processing — Colab received 18 working photos. The notebook printed 471.300 seconds after fresh job verification versus 627.014 on the M4. The four inference stages took 175.341 seconds versus 491.164. Camera calibration rose from 17.127 to 106.101 seconds. Setup and upload are separate. See docs/verification/try5_colab.md. Local bundle and geometry comparison pending.

- Step 3/4 T4 verification — downloaded try5-918a99390677 and disconnected. Matched the 18 input hashes and model revisions. Both jobs verified all 22 stages. Normalized spans differed by −1.47% and +0.02%. The GPU run lost one camera, leaving a partial window that fusion deferred. It retained three doors, TV and cabinet, with a deeper illustrative shelf. Both verdicts remain revise. Tiny transport differences precede inference. See docs/verification/try5_colab.md and docs/ASTRA_HANDOFF.md. Chrome verified all four paired views. 137 tests and 20 freeze hashes passed. No threshold changes or blind testing.

- Phase A intake — four synthetic replay tests passed. An empty workspace received 18 hash-matched photos, 18 transport images and raw alignment from the recorded model. Verified that the staged arrays contain only points and confidence. Recovered calibration connected 16 cameras after refinement. Proceed to freshly computed segmentation.

- Phase A runner — the single command in docs/verification/try5_phase_a.md completed 21 stages from an empty run folder in 412.099 seconds. All three segmentation models ran locally. The camera decision remains revise. A second workspace recovered from an interrupted capture, reused intake and regenerated capture and pixels after a capture checksum mismatch. Nine focused tests passed. Proceed to offline inspection and comparison against the frozen reference.

- Phase A verification — all 20 freeze hashes passed. The read-only comparison in scripts/verify_try5.py confirmed all eight JSON payloads match apart from source hash values and the camera sheet is byte-identical. Chrome displayed the offline preview. The unchanged run reused 21 verified checkpoints in 3.347 seconds. All 111 tests passed with existing synthetic camera warnings. Phase A passed locally. Both shelf variants still require revision. Keep Step 10 closed and the reference frozen. Fresh alignment is the next proposed experiment.

- Phase B intake — two synthetic checks passed for mixed formats, identical stems, ordering, exclusion of unrelated files, minimum count and changed inputs. The local inference package imports on the M4. Proceed to fresh dense inference. No previous recording enters photo intake.

- Phase B integration — `--fresh` staged 18 photos and ran capture checks in the isolated try5-fresh workspace. The overlap audit warned of disconnected groups. Preserve this warning and check actual camera matches. All 14 Try 5 tests passed, including synthetic alignment, source order, invalid depth, corruption and an intake test with replay disabled. No real alignment result claimed at this checkpoint.

- Phase B result — local CPU inference from 18 working photos generated 18 new dense maps. The first five stages took 211.186 seconds in total. Calibration connected 16 views, with 29 supported pairs and median held-out pair error dropping from 16.21 to 1.89 depth pixels. Two cameras remain unsupported. Resumed to the frozen plane check and paused there. All 115 tests passed with existing synthetic camera warnings. All 20 freeze hashes passed. Step 3/4 is next. No new room or full downstream build has been verified with fresh alignment.

- Phase C function — three synthetic function checks passed. Independent calls use unique fresh jobs. The interface preserves a revise verdict and rejects replay, promotion, collisions and missing previews. Started a photo-only run from an empty folder with the invoking Python for every stage. Evaluation pending.

- Phase C input and coverage checks — the camera gate requires three connected views, so the public path now rejects fewer than three photos before inference. A real two-photo call stopped in preflight without geometry. All 19 Try 5 tests passed. The full run connected 16 cameras over 29 supported pairs. Calibration emitted numerical warnings, but camera matrices and centers agreed with the earlier independently executed fresh run to within 5 × 10⁻¹².

- Phase C diagnostic viewer — removed fixed verdict text and room-dependent assumptions from the presentation. A synthetic shell test deferred unsupported shelf and window candidates. Headless Chrome hid the shelf controls and showed the correct review status. All 20 focused tests passed and the earlier 21-stage replay still passed its frozen comparison.

- Phase C end-to-end — one call from just the 18 working photos completed 22 stages in 619.443 seconds with no cached stages or retries. All 22 checkpoints verified. The model has four walls, two doors, one continuous window, the TV assembly and an illustrative tray. The bookshelf fell behind its support and the third door lost cross-view support. All 300 solid pairs cleared. Three wall junctions and the surround sides failed camera validation. Retain revise. All 121 tests and 20 freeze hashes passed with numerical warnings noted in verification. Step 3/4 passed for execution. Freeze before Step 4/4 blind testing.

- Step 3/4 opening revision — a weak door label previously vetoed a physically plausible aperture before frame fitting. A new proposal path requires two matching views, floor, lintel, jambs and visible depth through the wall. The isolated check recovered a two-view provisional opening. Eight outline tests passed, including flat surfaces, missing edges, occlusion and duplicate views. No leaf angle, material or hidden construction inferred.

- Step 3/4 shelf revision — the new 22-stage photo run recovered the third door as provisional. Its six-view camera check rejected placement. The shelf median was 0.00439 relative units behind a stable wall, within the 0.00599 median absolute deviation. Testing the room-facing depth improved grouped mask agreement from 76.5% to 92.1%. All 14 fusion tests passed. The resumed construction cleared 465 pairs and four openings. Integration stopped because the default tray would cut into the top bay. Keep the observed boards and report the clearance conflict.

- Step 3/4 integrated revision — resumed from the verified fresh run. Three doorway openings, one continuous window and the wall-backed shelf are present. All 1,128 solid pairs cleared. The illustrative tray overlaps the shelf, so the preview preserves the detected boards and flags the conflict. Shelf outline agreement was 94.6% overall but 0% in the single extra view. The recovered doorway scored 14.1% in four other views. Reject its placement and retain both hypotheses provisionally. Verified both 22-stage jobs, both cutaways, five repeated preview digests, 127 tests and 20 freeze hashes. Camera warnings persist. See docs/verification/try5_phase_c.md. Blind evaluation is pending.

- Step 3/4 local UI — the loopback upload service starts the public reconstruction function with a fresh job ID. Four synthetic HTTP checks passed. Chrome submitted the 18 development photos through the file picker. All source hashes matched and the fresh run started with no reused stages. Confirmed that reloading shows live progress and the earlier viewer remains usable. See docs/verification/try5_ui.md. Blind evaluation is still pending.

- Step 3/4 UI checks — added the Mac launcher and reused the existing HEIC converter. All 18 original HEIC files converted to the same hashes as the prepared working photos. Chrome checked selection, removal, duplicate handling, an invalid photo, progress after refresh, the four reviewer poses, switching photos, alternate depth and Back navigation. All 133 tests passed with the known camera warnings. Keep optional room labels browser-local and independent from the reconstruction.

- Step 3/4 UI verified — the 18-photo browser job completed 22 fresh stages in 714.713 seconds with no reuse. The model and camera measurements matched the revised development run except for source digests. The camera sheet and summary were byte-identical. Browser downloads matched the three generated files. Verified reopening the completed scan after restarting the final server. Keep the revise verdict and the shelf clearance warning. No unseen room has been processed.

- Step 3/4 Zen UI fix — reproduced missing styles by opening viewer/index.html directly. Relative assets now load a local launch page. Zen followed the link to the scanner, rendered the model and opened a saved review. All 134 tests passed. No inference or geometry changes.

- Step 3/4 GitHub checkpoint — README now covers setup, the local UI, the Python and CLI entry points, all 22 fresh stages and a workflow diagram. An isolated copy with a new Python 3.12 environment and cached downloads passed all 134 tests. Alignment and segmentation imports passed. The README stage sequence matches workflow(True). Generated Try 3 outputs join the other large local run artifacts in .gitignore. No room data or inference changes.

## Try 4 — Wall-centric reconstruction from ordinary photos

Recover editable, approximate architecture and durable attached assemblies from unordered RGB photos. Keep a separate appearance layer. No new capture, LiDAR, measured scale or human editing required for the experiment. Defer materials, quantities and design until geometry passes. Preserve uncertainty and report missing coverage. No room-specific coordinates, filenames, counts, named wall assignments, old model placements or user descriptions as inference inputs. Room 001 feedback is evaluation only.

### Why Try 3 failed

Try 3 failed the generalized geometry objective. Its gallery and export worked, but the current masks came from fixed bands, dark boxes and filename hints. Registration masks were packaged but unused. The alignment adapter lost crop transforms, camera intrinsics and validity masks. Finite checks retained zero placeholders. PCA followed point spread diagonally across the room. The fitter assigned openings to nearest box faces and reused scaled Try 2 placements for all eight interior features. Tracks never drove fitting. The TV and board coincided, and feature rendering disabled depth tests. Surface proximity against coarse bands could not verify projected boundaries. File existence and segmentation scores were mistaken for validation. See docs/decisions/try4_reset.md.

### Frozen ten-step sequence

1. Verify original and transport images. Recover pixel transforms and valid depth masks. Check crop boundaries, round trips and independent edge agreement.
2. Recover camera calibration and test shared geometry using matched features in different photos. Flag unsupported views. Rerun alignment if the evidence is inadequate.
3. Estimate vertical and dominant plane directions from surface normals. Inspect top-down support, floor, ceiling and candidate corners. Test on disjoint view subsets. Allow alternatives to a rectangular shell.
4. Run real structural and instance segmentation on every full view. Evaluate Grounding DINO with SAM 2 and a semantic baseline. Preserve pixel masks, confidence, model provenance, explicit misses and exclusions. Development review of evidence before promotion.
5. Refine connected wall segments and floor plan against planes, image lines and architectural masks. Separate clutter and occlusions. Validate junctions, recesses and unresolved boundaries.
6. Associate instances across cameras via supporting planes, projected boundaries, feature matches and visibility. Test for wrong merges and missed identities.
7. Rank views independently for outlines, depth and appearance. Fuse in surface coordinates. Preserve contradictions and uncertainty. Verify on alternate views.
8. Construct hierarchical geometry with openings, frames, layered attachments and ceiling profiles. Check contact, containment, intersections and physical ordering. Consume accepted fused records only.
9. Render geometry through source cameras and measure boundary errors against independent image evidence. Report visibility, coverage and failures per feature. Reject inconsistent models.
10. Export versioned structured JSON and a neutral, depth-tested editable browser model. Verify offline inspection, references and known limitations. Validate generalization on another room before claiming it.

Use data/runs/<run_id>/output_try4/ for all generated results. Historical inputs allowed for migration are the frozen manifest, original photos, transport images and raw alignment with camera metadata. Discard old semantic masks, tracks, shell and geometry priors. Explicitly label recovered calibration and scale assumptions. Use local deterministic checks first and portable Colab adapters when needed. For each step give the input, output, purpose, impact, verification and decision. Record runnable checks and a written verification result before advancing. Human review is internal development QA. Continue autonomously until genuine visual ambiguity or a required cloud action. No inferred hidden structure or promotion based solely on a file being present.

### Try 4 execution checkpoint

Step 9.3 geometry is frozen at commit 3ad75f1 for the unattended preview experiment. Preserve the integrated reference and run future experiments in separate workspaces. See docs/decisions/try4_unattended_preview.md for the proposed automation sequence. No geometry refinement or Step 10 acceptance is implied. See docs/decisions/try4_generalization.md for the cross-home plan. Preserve the Step 8 and Step 9 baselines. The frozen preview fails camera validation. Inspect output_try4/alignment_review.html and revise placement before Step 10. Report visibility, exclusions and disagreements before any export. Keep the default tray out of accepted construction. Show its clearance conflicts in the combined preview. Construct preview geometry only from accepted Step 7 records in the verified construction handoff. Keep provisional openings explicit and uncertain storage deferred. Retain Step 5 walls as provisional association supports. Do not assume a closed footprint or use agreement with a wall alone to establish identity. Step 4 development review permits diagnostic wall and floor fitting only. Use learned masks with geometric checks. Keep review answers, inferred openings and the ceiling template out of wall placement. Never promote raw detections or the review page's default selection. See docs/verification/room_001_try4.md for commands and evidence.

#### Try 4 findings log

- Steps 1–3 verified the pixel transforms and depth exclusions for 18 photos. Recovered calibration supports 16 views for geometry. Dominant plane directions repeat across subsets, but plane offsets and junctions still compete. Scale is relative.
- Step 4 produced full-view learned masks. Cross-view evidence distinguishes the television from window proposals. Door and storage identities remain uncertain. Ceiling fits do not transfer reliably between view groups. The fallback is for illustration only. The four input contracts and 29 tests passed on resume, with numerical warnings in the existing synthetic camera tests. Proceed to diagnostic wall fitting.

- Step 5 first fit — 16 connected cameras produce a provisional 4.59 × 5.40 relative envelope. W3 and W4 repeat under four held-out splits. W1 and W2 shift by 0.36 and 0.32 units. Only W3–W4 has shared adjacent surfaces and strong vertical support. Floor samples continue beyond W1. No return-face pair confirms a recess. Median held-out seam error is 21.8 transport pixels. All 36 tests passed. Run `.venv-try4/bin/python scripts/try4_walls.py data/runs/room_001` and inspect `output_try4/wall_review.html`. Decision — revise Step 5. These labels and values are evaluation results only.

- Step 5 visibility check — inspect the wall elevations in the same offline viewer. W1 has 40% conflicting elevation cells. A second offset improves agreement locally but lacks connecting return faces. W2 has only 1% repeated, uncontradicted wall surface support. Do not infer a recess, solid faces or closed footprint. Next investigate cross-camera depth drift before Step 6. All 38 tests passed and the four wall outputs reproduced byte-for-byte.

- Step 5 rough preview — retain tentative planes in the cutaway. W1's local alternatives differ by 6.44% of the room span. On W2, seven camera medians on wall pixels outside window regions give a median 1.66% of the room width from the fitted position, with wide scatter. Treat this as a cross-check only. Never equate blind or glass depth with wall placement. All 39 tests passed. Geometric uncertainty remains explicit.

- Step 5 review — proceed to cross-camera association with all four estimated walls for this evaluation. Preserve competing offsets and unidentified surfaces. All 39 tests passed on resume. No feature identities or geometry accepted.

- Step 6 association — run `.venv-try4/bin/python scripts/try4_associate.py data/runs/room_001`. The 16 connected views yielded 95 observations, 81 links and 16 provisional tracks covering 55 observations. Forty remain singletons. The 459 comparisons include 29 visible disagreements and 116 incompatible support pairs. No track includes two observations from one camera or a vetoed pair. Twelve potential splits warrant review. A wider window mask suggests a shared opening across two tracks without merging them. All 48 tests passed. Decision — inspect masks and missed associations before fusion. Never use these room results as priors.

- Step 6 visual review — run `.venv-try4/bin/python scripts/try4_track_review.py data/runs/room_001` after association. Two door candidates repeat in five views each. A third is a two-view rim match. Two groups of three window views have one possible shared opening. The TV, backing, lower cabinet, shelving and separate monitor are visually consistent across views. Storage remains unresolved and several bed masks are missed. All 49 tests passed. Four outputs reproduced byte-for-byte and Chrome verified image loading, filters and QA serialization. Decision — revise or defer uncertain identities before Step 7. All review findings are evaluation only.

- Step 6 handoff — the reviewer requested one continuous window for this evaluation and deferred the wardrobe. The association file passes schema, link and source checks. All 49 tests passed again. Proceed with Step 7 diagnostics using general evidence rules. Keep separate component observations, unstable walls and weak identities explicit. The review decision is evaluation metadata only.

- Step 7 fusion — run `.venv-try4/bin/python scripts/try4_fuse.py data/runs/room_001`. Nine diagnostic wall-relative estimates cover ten tracks. Six other tracks and all 40 singletons stay out of fitting. The window is one continuous hypothesis. Its width varies substantially and the wide mask extends past the candidate corner. The wardrobe is deferred. Holding out nearby cameras together exposes optimistic scores from overlapping viewpoints. All 59 tests passed. Inspect projections before geometry. These findings do not supply parameters.

- Step 7 visual review — run `.venv-try4/bin/python scripts/try4_fusion_review.py data/runs/room_001` after fusion. The screen and backing reach 100% and 98% median projected edge agreement with withheld masks. The wood door and shelving reach 78% and 77%. The continuous window scores 14% and the fitted extent cuts into a blind. A per-view depth alternative performed worse. Preserve both width hypotheses and defer the wardrobe. The full 60-test suite passed with existing camera warnings. Three outputs reproduced byte-for-byte. Decision — keep the review open and leave geometry unchanged.

- Step 7 handoff — reviewer allows the provisional support and fused continuous window estimate for the Step 8 preview. Run `.venv-try4/bin/python scripts/try4_handoff.py data/runs/room_001 --provisional-openings`. Four supported and four provisional records pass. The monitor lacks reliable attachment evidence. The original 60 tests and three new gate checks passed. No accepted geometry for export.

- Step 8 construction — run `.venv-try4/bin/python scripts/try4_construct.py data/runs/room_001` after the handoff. Eight approved previews yield 31 solids including four clear framed openings. All 465 solid pairs pass. Screen, backing and cabinet face offsets remain ordered. The optional ceiling default collides with the shelving and stays separate. A misplaced synthetic frame exposed a missing reveal check. Added section containment and complete coverage checks. All 71 tests passed. Inspect the resulting model before camera validation.

- Step 8 visual review — run `.venv-try4/bin/python scripts/try4_construction_review.py data/runs/room_001`. Two cutaways, a horizontal section, wall elevations and a separate tray study are available offline. Source crops are displayed for QA only. Chrome verified all eight presets and eight feature selections. All 72 tests passed. Construction input, solids and viewer reproduced byte-for-byte. Decision — retain the approximate preview for review. Dimensions, window extent and ceiling clearance remain uncertain. Step 9 camera validation is pending.

- Step 8 review — proceed to Step 9 on the unchanged preview. Rechecked all three construction digests and ran all 72 tests successfully. Keep the ceiling study, deferred records and reviewer opinions outside the alignment test. Approval to evaluate geometry does not establish accuracy.

- Step 9 source-camera checks — run `.venv-try4/bin/python -W error scripts/try4_alignment.py data/runs/room_001`. Fixed solids and camera poses yield 57 feature comparisons and 67 seam comparisons across 16 connected originals. Two unsupported cameras are excluded. W1 doorway drops from 75% edge agreement in fusion views to 21% elsewhere. The W2 window loses to shifted controls by 19 percentage points. Reject both placements for export. W3 and W4 floor seams are more consistent. Eight new checks and all 80 tests passed. Decision — revise, retain the frozen preview for inspection.

- Step 9 visual review — run `.venv-try4/bin/python scripts/try4_alignment_review.py data/runs/room_001` after the alignment command. The offline report compares photos, edges, model renders and blends. W3 and W4 read well in frontal views but other angles expose failures. Only two shell boundaries pass the strict test. All 82 tests passed, with existing synthetic calibration warnings. Four Step 9 files reproduced exactly and the three Step 8 digests stayed unchanged. Decision — revise before export. Check camera drift and support planes before resizing openings.

- Step 9.1 handoff — reran all 82 tests and verified all seven Step 8 and 9 output digests. The rectified shelving photos show recurring bands and unequal gaps. Prior tray fits varied between splits. Test shelves and rounded versus sharp tray corners as hypotheses. Keep template studies outside accepted construction. No reconstruction input derives from the reviewer’s description.

- Step 9.1 shelving — six original views independently support an uneven pattern. Each held-out fit found seven horizontal bands and one divider axis. Mean contrast support was 76.3% against 47.1% for equal spacing. The uppermost bay has weak divider support. Outer rails and depth remain assumptions. Three synthetic checks passed. Keep the assembly isolated from construction.

- Step 9.1 tray — grouped predictions on 16 cameras matched both edges at 61 of 265 common stations versus 69 for the default. Outer and inner corner tests had seven and eight usable views respectively. Neither radius is resolved. Preserve the rounded default as a separate design study. All six targeted checks passed. No change to accepted geometry or export status.

- Step 9.1 review — run `.venv-try4/bin/python -W error scripts/try4_architecture_review.py data/runs/room_001`. Open `output_try4/architecture_review.html` locally. Chrome exercised all six shelf views, 16 tray views, overlays, alternatives and review serialization. All 88 tests passed with existing synthetic camera warnings. The studies JSON reproduced exactly and all seven frozen Step 8 and Step 9 hashes passed. Retain shelf detail for review, defer physical placement and keep the rounded tray illustrative. Step 9 remains revise.

- Step 9.2 handoff — the reviewer retained the default ceiling. Verified all ten frozen construction, alignment and architecture digests and reran the 88 tests. Five views cover the TV assembly. Partial crops and foreground furniture require explicit visibility checks. Evaluate generic face layouts without assuming a particular number of divisions or a wall assignment.

- Step 9.2 visible faces — verified a single panel line in five held-out views. Three cabinet divisions matched all 12 usable checks with three more out of coverage. The possible next division from spacing missed both scorable checks. Preserve it only as an optional hypothesis. Five synthetic tests passed. No inferred drawer interiors or fasteners.

- Step 9.2 TV surround — repeated vertical marks appear on seven exposed side regions across five views. Median holdout disagreement was 4.2% of the measured spacing and 3.3% of panel width for side placement. Seven focused tests passed. Show a schematic surface pattern only. Groove depth, individual counts and hidden extents remain unresolved.

- Step 9.2 offline review — run `.venv-try4/bin/python -W error scripts/try4_media_review.py data/runs/room_001` and open `output_try4/media_review.html`. Additional exposed strips below the panel support a longer surround. Chrome verified camera overlays, optional spacing, layer separation, comparison and QA. All 97 tests passed with existing synthetic camera warnings. All ten prior digests stayed unchanged. Keep cabinet placement provisional and the unconfirmed seam off by default. Step 9 remains revise.

- Step 9.3 handoff — one development room only. Recorded the proposed multi-home evaluation split, alternatives and deployment gates in docs/decisions/try4_generalization.md. All 13 baseline digests and 97 tests passed. Combine reviewed details only in a diagnostic variant. Keep the shelf and tray conflict explicit.

- Step 9.3 geometry — integrated_preview.json holds the combined review variant. The tray remains at its default height. Lowering the shelf cap by 4.0% of room height and shortening the sides clears it without moving interior levels. This is a display assumption. All 1,128 box pairs and four opening checks passed with no remaining tray clearance flags. Test the illustrative and fused shelf depths separately.

- Step 9.3 alignment — 16 cameras scored and two excluded. With the template depth the shelf outline falls from 92.7% to 58.0% median edge agreement. The fused front variant scores 92.6% but fails the single other view. Cabinet improves from 78.9% to 86.2%. Tray edges reach 42.9% and surrounding panel sides fail at 36.6%. Keep both depth variants diagnostic. Four focused checks passed. Decision — revise.

- Step 9.3 review — open output_try4/integrated_review.html or integrated_cameras.jpg. The viewer combines the four requested assemblies and compares the shelf variants and Step 8 baseline with the source photos. Chrome passed all 48 camera renders and four 3D presets. All 101 tests passed with prior numerical warnings. The 13 frozen files stayed unchanged. Decision — revise geometry and camera support before export or any generalization claim.

- Geometry freeze — saved 20 verified outputs under output_try4/frozen/step_9_3_3ad75f1 and committed their digest list. Both camera verdicts remain revise. All 101 tests passed with existing synthetic camera warnings. The next proposed milestone is a clean, resumable folder-to-preview job, followed by a fresh GPU run and a blind second household. No new inference or geometry edits.

## Objective

Build a deliberately small technical POC that proves this workflow:

1. A homeowner uploads 8–16 room photographs.
2. The system assesses image quality and coverage, requesting specific missing views.
3. A reconstruction pipeline produces a visual room representation and metadata.
4. A browser viewer displays the room and lets the user select a wall/surface.
5. The user either generates a conceptual wall-design image or places configurable 3D components.
6. The user can export the selected result.

This is a feasibility POC, not a production application. Do not add authentication, payments, project management, contractor workflows, cost estimation, or a React Native/Expo client during this plan.

## Working rules

- Work in small vertical slices. Each phase must have a runnable demo and a written verification result before the next phase begins.
- Do not hardcode rules, polygons, coordinates, dimensions, object locations, or image-name branches for the current room or any single evaluation image unless the user explicitly requests a temporary diagnostic fixture. The product is a generalized room workflow; room 001 is an evaluation dataset, not a template for production logic.
- Any temporary room-specific diagnostic fixture must be isolated, clearly labeled as non-production, excluded from the generalized pipeline, and never used to claim segmentation or reconstruction quality.
- If segmentation is wrong, improve the segmentation/evidence layer itself or add a human-review mechanism; do not repair the result with image-specific geometry overrides.
- Human review is development-only evaluation tooling, not a homeowner-facing product requirement. It must exist at multiple pipeline checkpoints and produce concrete artifacts plus machine-readable feedback decisions.
- Keep Python processing independent from the web UI. The UI consumes versioned files through the data contracts below.
- Preserve two representations:
  - `visual`: point cloud/mesh or other captured appearance.
  - `structured`: editable surfaces, features, materials, and placed components.
- Never let an AI-generated concept image silently modify the structured room model.
- Treat dimensions as approximate. Preserve architectural shape and features such as recesses, extensions, openings, and built-ins.
- Do not infer hidden geometry without evidence. Mark uncertainty in metadata.
- Verify repository/checkpoint/provider licences before integration; record the decision in `docs/decisions/`.
- Prefer deterministic checks first. Add model-based checks only when a baseline and failure examples exist.

## Target repository shape

```text
AGENTS.md
README.md
docs/
  decisions/
  datasets/
  verification/
src/
  capture/
  reconstruction/
  geometry/
  design/
  schemas/
viewer/
notebooks/
tests/
outputs/                 # local/generated artifacts; do not commit large files
```

The exact framework choice is deferred until Phase 0. The likely stack is Python for processing and Next.js + TypeScript + Three.js for the viewer.

## Execution environment

Use a local-first architecture with an on-demand cloud worker:

### Local MacBook Air M4

Run these locally:

- Repository, Git, documentation, schemas, fixtures, and tests.
- Image-quality and duplicate checks.
- Dataset preparation and output inspection.
- Geometry post-processing where practical.
- Next.js/Three.js viewer and local API.
- Small CPU/MPS experiments.

The M4 has an Apple GPU accessible through PyTorch MPS, but MPS is not the same runtime as NVIDIA CUDA. The official VGGT example selects `cuda` and uses CUDA-specific mixed-precision logic, so local MPS support should be treated as an experiment, not the primary reconstruction path.

### Google Colab GPU worker

Use Colab only for GPU-dependent reconstruction experiments:

- Start a fresh GPU runtime when needed.
- Clone/install the pinned reconstruction dependencies.
- Upload or mount the current test-room input bundle.
- Run the versioned reconstruction runner, not ad-hoc notebook logic.
- Download a complete output bundle back to the local repository.
- Disconnect the runtime after the run.

Colab resources and GPU types are availability-dependent, and free runtimes are not guaranteed. Therefore the POC must not depend on a persistent Colab filesystem or a live Colab server. The local app must work from previously exported reconstruction fixtures.

### Optional later GPU provider

Evaluate RunPod or another persistent GPU provider only if Colab becomes a bottleneck due to repeated runs, session timeouts, or unavailable hardware. Do not introduce it before the Colab runner and output contract are proven.

## Concrete operating procedure

For each reconstruction experiment:

1. **Prepare locally:** place a room under `data/runs/<run_id>/input/images/`, validate the image manifest, and run capture checks.
2. **Freeze the input:** write a manifest containing image filenames, hashes, dimensions, and the code/schema version. Do not modify images during the cloud run.
3. **Open Colab:** select a GPU runtime and run the repository's notebook entry point. The first cell must print Python, PyTorch, CUDA, GPU name, available memory, and git/code version.
4. **Run inference:** execute the same `src/reconstruction/` runner used by the local code, with only device and input/output paths supplied by the notebook.
5. **Export:** produce point cloud, camera data, depth/point maps where supported, preview, logs, and `reconstruction_metadata.json` under the run directory.
6. **Return locally:** download the output bundle into `data/runs/<run_id>/output/` and run local schema validation plus artifact checks.
7. **Review:** inspect the preview/point cloud and write a short human verification note under `docs/verification/`.
8. **Decide:** mark the run `proceed`, `revise`, or `stop` before changing the reconstruction pipeline.

The notebook is an execution adapter, not the source of truth. A Colab reset must never require manually reconstructing pipeline code.

## Freeze-point plan

Before implementation begins, freeze these decisions:

- Local repository is the source of truth.
- Colab is the initial GPU worker; it is not a production backend.
- Phase 0 is fully local and GPU-free.
- Phase 1 is fully local and GPU-free.
- Phase 2 is the first phase allowed to require Colab.
- Every cloud run returns portable artifacts that the local viewer can open without Colab.
- VGGT is an experiment behind a reconstruction interface, not a permanent product dependency.
- The original VGGT checkpoint and the commercial-use checkpoint are treated as separate licensing decisions; only a checkpoint explicitly permitting the intended use may be used for product-oriented experiments.

## Phase-to-environment map

| Phase | Primary environment | Cloud required? | Local acceptance test |
|---|---|---:|---|
| 0. Setup/contracts | Mac | No | Schemas and smoke test pass |
| 1. Capture assessment | Mac | No | Reports and recommendations match fixtures |
| 2. VGGT baseline | Colab GPU | Yes, initially | Downloaded artifacts validate and open locally |
| 3. Structured model | Mac + optional Colab outputs | No | Room model links to a reconstruction fixture |
| 4. Viewer | Mac | No | Viewer works with saved fixtures and no Colab session |
| 5. Modular components | Mac | No | Design spec reloads and renders locally |
| 6. Language interpretation | Mac/API as needed | No | Supported prompts validate independently |
| 7. Concept images | Hosted provider | No GPU assumed | Assets and masks are reproducibly stored |
| 8. Export/demo | Mac | No | End-to-end demo works from saved artifacts |

## Data contracts

All phase boundaries use files rather than private in-memory objects.

- `capture_report.json`: image count, per-image quality findings, duplicate findings, coverage observations, recommendations, and status.
- `reconstruction_metadata.json`: pipeline/version, coordinate convention, inputs, runtime, confidence/limitations, and output paths.
- `room_model.json`: schema-versioned room, surfaces, architectural features, approximate dimensions, material observations, and confidence values.
- `design_spec.json`: validated supported components, positions, dimensions, materials, and unsupported-request explanations.
- `design_asset.json`: source image, mask, prompt, provider, output images, and conceptual-status label.

Every contract must have JSON Schema validation and at least one fixture before it is used by another phase.

## Phased execution plan

### Phase 0 — Repository and evaluation harness

Goal: make the POC reproducible before adding computer vision.

Deliver:

- Minimal Python environment and web/viewer skeleton.
- `README.md` with local setup and Colab usage.
- A small, permission-cleared test dataset manifest (start with 2–3 rooms, not a large dataset).
- Schema validation tooling and a standard output directory.
- A licence/dependency decision log template.

Verification gate:

- A clean setup command succeeds.
- A fixture validates for every initial contract.
- A smoke test writes an artifact under `outputs/` and records its version.
- No GPU is required for the local smoke test.

### Phase 1 — Capture quality and coverage POC

Goal: determine whether uploaded photos are usable and produce actionable guidance.

Implement deterministic checks for blur, exposure, image dimensions, and near-duplicates. Add a simple coverage baseline based on image metadata/feature matching or a documented heuristic; do not present it as reliable room understanding yet.

Verification gate:

- Tests cover good, blurry, dark, overexposed, duplicate, and insufficient-view fixtures.
- The report identifies each issue and emits a specific recommendation.
- A human review of at least two rooms confirms recommendations are understandable.
- Known limitations are written down before proceeding.

### Phase 2 — Reconstruction baseline

Goal: run one reconstruction candidate end-to-end on a room.

Evaluate VGGT first in Colab, keeping the runner importable outside the notebook. Export camera information, depth/point maps, point cloud, preview, and metadata. Keep paths and device settings configurable.

Verification gate:

- One documented room run completes from an input manifest.
- The point cloud and preview can be opened independently.
- Coordinate convention and units are documented.
- Runtime, VRAM/GPU assumptions, failure modes, and licence status are recorded.
- A second room is run to detect obvious brittleness.

If VGGT cannot meet the baseline, evaluate an alternative before building more UI. Do not hide a failed reconstruction behind a mock result.

### Phase 3 — Structured room model

Goal: create an approximate editable model alongside the visual reconstruction.

Start with manually assisted or semi-automatic geometry if necessary. Represent walls, floor, ceiling, openings, recesses/extensions, and major built-ins with confidence and evidence references. Use Open3D/Trimesh only where they reduce complexity.

Verification gate:

- `room_model.json` validates and links to the visual reconstruction.
- At least one rectangular room and one room with a recess/extension are represented.
- A human can identify the major walls and architectural features from the model.
- Missed/uncertain features are explicit rather than silently flattened.

### Phase 4 — Three.js inspection viewer

Goal: make the outputs inspectable in a browser.

Implement loadable fixtures first, then connect real Phase 3 outputs. Support orbit, zoom, pan, visual/structured toggles, surface metadata, and wall selection. Keep the first renderer simple.

Verification gate:

- A user can open a fixture without Python running.
- The point cloud/mesh and structured surfaces are visibly distinguishable.
- Selecting a wall shows its stable ID and metadata.
- The selected wall ID survives reload and is available to later design flows.

### Phase 5 — Modular 3D design slice

Goal: prove predictable editable renovation geometry.

Implement a small parametric library: TV panel, floating TV cabinet, bookshelf, floating shelves, wall panelling, and simple storage cabinet. Add dimensions, position, material, colour, add/remove, and validation. Begin with a local material catalogue and a schema-driven design spec.

Verification gate:

- A selected wall accepts at least one component and rejects invalid dimensions/placements with a visible explanation.
- Components remain editable after reload.
- Material changes affect the 3D preview without changing room geometry.
- The component list and placement serialize to `design_spec.json`.

### Phase 6 — Natural-language interpretation

Goal: map a narrow set of supported requests to the modular library.

Support only a documented vocabulary for styles, supported components, relative placement, materials, and warm LED lighting. Validate the result and explain unsupported requests. Use a provider abstraction if an LLM is introduced.

Verification gate:

- A fixed set of example prompts produces schema-valid specs.
- Unsupported components are reported instead of replaced silently.
- A human can edit/approve the interpreted spec before geometry changes.
- Interpretation is tested independently from the viewer.

### Phase 7 — Masked conceptual image designs

Goal: prove constrained visual alternatives without confusing them with 3D truth.

Generate a wall/region mask from the selected wall or a controlled manual mask. Add an image-generation provider interface, preserve the original image, prompt, mask, provider metadata, and outputs, and composite untouched regions back when appropriate. Label every output as conceptual.

Verification gate:

- Three alternatives can be generated or a deterministic provider stub is available for offline tests.
- Original, mask, prompt, and outputs are reproducibly associated with a wall ID.
- Unmasked areas are checked for unintended changes.
- The generated image does not update `room_model.json` or component placement.
- Provider, cost, privacy, and licensing decisions are recorded.

### Phase 8 — Export and end-to-end demonstration

Goal: package one understandable POC journey.

Export a selected design with a high-resolution visual, original photograph, selected wall/area, description, material references, component list, and provenance/status labels. Add a short scripted demo using the known test room.

## Try 2 — Geometry-first structured room reconstruction (current frozen plan)

This is the current execution plan. The goal is an approximate, editable architectural model of the photographed room, not a dense textured point cloud.

### Why the previous experiment is closed as a failure

The VGGT raw point-cloud experiment is recorded as a complete failure for the geometry objective. It produced a technically valid export, but not a usable room model:

- 18 input images produced 2,415,849 exported points with duplicated, smeared, and spatially inconsistent surfaces.
- The preview showed incoherent wall, ceiling, and floor geometry rather than a recognizable room shell.
- The local sparse-SfM comparison registered only 6 of 18 images; 12 images failed PnP pose estimation.
- The export retained a global confidence percentile but did not perform cross-view consistency filtering, plane fitting, or architectural layout extraction.
- The Colab run required a manual tensor-shape correction and dependency workarounds, so the notebook was not yet an exact reproducible runner.

The failure is not evidence that room geometry is impossible. It is evidence that a raw dense point cloud is the wrong final representation for this POC. VGGT remains an optional evidence source, not the room-model output.

### Frozen Try 2 objective

Infer a low-dimensional structured room shell from the existing photographs and render it in a browser. The shell may be rectangular, pentagonal, L-shaped, or composed of connected rectangular regions.

The model must support:

- floor and ceiling polygons;
- wall segments and wall junctions;
- doors, windows, and other openings;
- recesses, extensions, and built-ins;
- major interior objects such as a bed, table, TV panel, cabinet, or bookshelf;
- evidence image references and confidence per model element;
- explicit unknown/unseen geometry rather than invented geometry.

### Frozen Try 2 architecture

Use a hybrid pipeline inspired by RoomPlan, LayoutNet, NonCuboidRoom, and plane-based reconstruction:

1. **Photo evidence:** produce per-image semantic regions, object masks, boundary contours, and straight line segments.
2. **Multi-view alignment:** use MASt3R/DUSt3R as the primary candidate for unposed RGB image alignment; keep VGGT as a comparison/fallback evidence source. Do not treat either raw point map as the final model.
3. **3D lifting:** use estimated camera poses and depth to lift segmented regions into a common coordinate system.
4. **Architectural fitting:** classify structural evidence, fit floor/ceiling/wall planes, recover wall junctions, and construct a polygonal floor plan. Prefer planes and connected wall segments over arbitrary point-cloud geometry.
5. **Feature fitting:** attach doors/windows to wall planes and fit major furniture/built-ins as approximate boxes, planes, or shallow extrusions. Keep movable objects separate from the architectural shell.
6. **Browser render:** export `room_model.json` plus a low-poly mesh/GLB or equivalent self-contained artifact. The browser must show the structured model, evidence overlays, confidence, and selectable walls/features.

### Try 2 execution slices and gates

**Slice 1 — Evidence overlays.** Produce a local report and browser/static overlays for wall, floor, ceiling, openings, and major object regions. Gate: a human can correct or accept the visible masks and boundaries.

**Slice 2 — Camera/image graph.** Establish image relationships and a common coordinate frame using the best available reconstruction candidate. Gate: camera relationships and overlap are inspectable; disconnected or unsupported views are marked.

**Slice 3 — Room shell.** Fit floor, ceiling, walls, junctions, and openings from the lifted evidence. Gate: the browser shows a coherent shell with stable wall IDs and uncertainty markers.

**Slice 4 — Interior features.** Fit TV panel, bed, table, window, cabinet, bookshelf, and similar features as separate approximate primitives. Gate: features are selectable, linked to evidence images, and do not alter the shell silently.

**Slice 5 — Final render.** Produce a self-contained browser artifact from saved local files. Gate: the model opens without Colab or a running Python process and a verification note records what is supported, approximate, or unknown.

### Try 2 non-negotiable rules

- A coherent simplified room shell is more valuable than a dense incoherent cloud.
- Segmentation and boundaries are evidence, not geometry by themselves; geometry is created by fitting connected planes and primitives in a shared coordinate system.
- Do not infer hidden walls or dimensions without evidence. Use approximate scale and label uncertainty.
- Do not start renovation-design features until the structured room shell renders coherently.
- Every slice must leave a runnable artifact and a written verification result before the next slice begins.

## Try 2 v0.1 findings and next frozen slice

### Try 2 v0.1 finding

Try 2 v0.1 successfully produced a browser-renderable structured 3D room model from the frozen room photo bundle. The model contains a coherent approximate floor, ceiling, wall shell, openings, TV panel, television, media console, bed, bookshelf, and table primitives. This is a meaningful geometry milestone and replaces the failed raw point-cloud presentation as the active product direction.

The model remains approximate relative-scale geometry. The false ceiling, furniture dimensions, wall thicknesses, object boundaries, and hidden surfaces are not yet captured at sufficient detail. The current local evidence pass is deterministic/semi-automatic and records line candidates plus explicit feature evidence; it is not yet a learned semantic segmentation system.

### Current next slice — semantic object and architectural feature evidence

Before applying materials, segment and inspect visible room elements from every photograph. The segmentation layer must cover as many supported categories as the images justify, including:

- walls, floor, ceiling, and false-ceiling/recess regions;
- doors, windows, blinds, and openings;
- TV, TV panel, media console, and wall panelling;
- bookshelf, shelves, cabinet, almirah/wardrobe, and built-ins;
- bed, mattress, blanket region, table, chairs, stool, and other major furniture;
- cables and small clutter where they affect geometry confidence.

For each image, produce an inspectable overlay and a versioned `feature_evidence.json` containing category, instance ID, mask or polygon/bounding region, boundary segments, confidence, and source image. Associate visible instances across photographs where the evidence supports the association. Keep movable furniture separate from the architectural shell.

The next acceptance gate is visual: a human must be able to inspect the overlays and see which boundaries are accepted, uncertain, or rejected before those regions are lifted into more detailed 3D primitives.

### Deferred next slice — material approximation

Materials begin only after the segmentation evidence gate passes. Use replaceable material descriptors rather than baking textures into geometry:

- semantic class: painted wall, wood, marble/stone, tile, fabric, glass, metal, or plastic;
- appearance parameters: base colour, roughness, metalness, normal/bump strength, pattern scale, and UV direction;
- optional photo-derived swatch or licensed PBR asset;
- provenance, confidence, and whether the result is an approximation.

The material system must support procedural PBR-style materials first, then photo-derived or licensed textures. It must preserve the structured room geometry and allow a material to be changed without changing object placement or wall geometry.

Verification gate:

- The full happy path works from upload to export.
- Failure states are demonstrated for bad capture, reconstruction failure, unsupported design request, and provider failure.
- Exported output is self-contained and readable by someone who did not build the system.
- `README.md` states what is proven, what is approximate, and what remains unsuitable for production.

## Definition of done for each phase

Do not start the next phase until all four are true:

1. The phase has a runnable command or demo.
2. Automated checks pass for its fixtures.
3. A human verification note exists under `docs/verification/`.
4. Known limitations and the decision to proceed, revise, or stop are recorded.

## First implementation task

The first executable slice is complete: `scripts/run_room_poc.py` takes the room photo folder and produces a local sparse point cloud, camera poses, metadata, static preview, and self-contained `viewer.html`. The verified run is documented in `docs/verification/room_001_sparse_sfm.md`. The next geometry task is to run VGGT on the same frozen bundle and compare its output before adding structured wall geometry.

## Try 2 current execution status — feature lift and confidence

The segmentation evidence is now connected to the structured 3D model by `scripts/lift_features_to_3d.py`. The current room bundle contains explicit primitives for the false-ceiling tray, TV wall elements, bookshelf, bed, table, chair group, window blinds, and the existing shell/openings. `feature_model_evaluation.json` records a confidence/accuracy proxy for every evidence category and requires every `modeled` item to resolve to a real feature or opening ID.

The proxy is intentionally not a dimensional accuracy claim: it combines evidence confidence, multi-view support, primitive-fit confidence, and an occlusion penalty because this dataset has no measured ground truth. The ambiguous storage-cabinet candidate remains `review_required`; generic dark rectangles are rejected rather than silently modeled. Verification is recorded in `docs/verification/room_001_try2_feature_lift.md`. Materials remain the next slice.

The first browser renderer showed only one face per feature and was visually mask-like. That renderer has been corrected to draw six-sided solids with depth sorting, shading, and visible thickness; the false-ceiling tray is now a volumetric primitive in the browser viewer.

## Try 2 material experiments — v0.1 started

Material experiments now run through `scripts/apply_materials.py` after geometry and feature lifting. Materials are a separate versioned layer: semantic target assignment, material confidence, rationale, and a deterministic procedural browser appearance. The current catalogue covers paint, tile, wood, wood/marble-look, fabric, glass, and blinds. Applying materials must not alter structured geometry or geometry confidence. Verification is recorded in `docs/verification/room_001_try2_material_experiment_v0.1.md`.

The browser viewer now defaults to an inside-room camera and provides South/TV, North/back, East/right, and West/left wall presets. The compass naming is a POC convention because the photos do not provide surveyed geographic orientation. Verification is recorded in `docs/verification/room_001_try2_interior_views.md`.

Material experiment v0.2 corrected the renderer so catalogue `base_color` values drive the visible 3D faces, then procedural grain/vein/weave/glass patterns are clipped to those faces. The TV wall is split into a grey main panel, a light-brown smaller TV backboard, and a matte wood/marble-look lower drawer shelf. Verification is recorded in `docs/verification/room_001_try2_material_experiment_v0.2_tv_wall.md`.

Correction: material experiment v0.2 is now marked **failed — do not accept**. It overfit the user's verbal description instead of independently deriving material zones from the source photos, and its 2D procedural canvas patterns were not visually credible. The next material experiment must be source-photo-derived and use a WebGL/PBR-capable rendering path; user descriptions are verification criteria only. See `docs/verification/room_001_try2_material_experiment_v0.2_failure.md`.

## Try 2 material experiments — v0.3 source-photo slice

Material experiment v0.3 is the current accepted baseline. `scripts/build_material_assets.py` extracts eight inspectable source-photo crop assets and records their provenance in `data/runs/room_001/output_try2/material_evidence.json`. `scripts/apply_materials.py` assigns those evidence-backed assets to the structured room materials without changing geometry. `scripts/write_webgl_viewer.py` writes a self-contained WebGL viewer that samples the source-photo textures on the actual room shell and volumetric features.

The v0.3 browser smoke test loaded the viewer and all eight texture files successfully. The result is source-grounded but not yet photorealistic: UVs are generic, lighting is simple, and the crops are not illumination-neutral PBR maps. User descriptions were not used for material assignment. Verification is recorded in `docs/verification/room_001_try2_material_experiment_v0.3_source_photo.md`.

## Try 3 — Photo-only structured reconstruction (frozen plan)

The next experiment deliberately uses the existing frozen room photographs without guided capture or LiDAR. The primary deliverable is a coherent, editable structured room model. Photorealistic rendering is a separate optional branch and must not block geometry progress.

### Try 3 objective

Convert the existing room photo bundle into an approximate room shell and major interior features that can be inspected, corrected, and rendered in a browser:

```text
existing photos
  -> image relationships and dense depth
  -> connected wall/floor/ceiling geometry
  -> openings and major feature primitives
  -> photo-overlay validation
  -> browser geometry viewer
```

### Try 3 technical approach

1. Keep the existing 18-image bundle frozen as the evaluation input.
2. Inspect image overlap, blur, wall coverage, corners, floor/ceiling evidence, and hidden regions.
3. Evaluate MapAnything with the Apache-compatible checkpoint first in Colab for unposed image alignment, camera relationships, and dense depth. MASt3R/DUSt3R may be research comparisons only after their license is separately approved. Do not use a raw point cloud as the final room model.
4. Fit a structured shell from planes and connected solids: floor, ceiling, walls, junctions, doors, windows, false ceiling, recesses, and extensions.
5. Fit visible interior features separately: TV panel, TV, media console, bed, table, bookshelf, almirah/wardrobe, blinds, and similar evidence-backed objects.
6. Produce two kinds of masks: `registration_masks` and `structural_masks`. Registration masks suppress people, pets, motion, and severe temporary clutter only when those pixels damage camera matching. Structural masks exclude movable chairs, stools, clothes, bags, loose objects, and temporary clutter from wall/floor/ceiling fitting while preserving static built-ins and architectural openings.
7. Keep original photographs unchanged. Store excluded regions as evidence with category, confidence, source image, and mask path. A movable object must not silently become room geometry, but it may remain visible in the source-photo visual layer.
8. Preserve doors and windows as structural evidence. Door handles and similar small cues may help identify an opening, but they are not themselves architectural geometry; model the door/opening and record the handle as a sub-feature only when useful.
9. Store source-image references, confidence, and approximate/observed status for every model element. Do not invent hidden geometry silently.
10. Project fitted geometry back into the source photographs and inspect overlays. Misaligned wall boundaries are model failures even if the browser orbit view looks plausible.
11. Render clean neutral geometry first. Do not map unrectified source-photo crops onto generic faces.
12. Attempt Gaussian Splatting as a separate photorealistic existing-room view only after the geometry evidence gate passes.
13. Attempt one Blender-based future-design render for a TV panel. If photorealism is unreliable, retain the clean geometry result as the accepted milestone.

### Try 3 acceptance gate

Try 3 passes when:

- the room shell is recognizable from multiple views;
- wall, floor, ceiling, opening, and false-ceiling boundaries roughly align with source photographs;
- major features are in the correct approximate locations;
- features are selectable and linked to evidence images;
- uncertainty is explicit;
- the browser opens from saved local files without Colab or a running Python process.

Photorealistic materials are optional and are not a gate for the structured geometry milestone.

### Try 3 exclusion policy

The goal is to reconstruct the room and durable attached elements, not every item visible during capture. Exclude people, pets, clothing, bags, loose clutter, temporary stools/chairs, and other movable objects from structural geometry. Keep built-in furniture, doors, windows, blinds, false ceilings, wall panels, and other evidence-backed attached elements in the structured model. Use a human-reviewable segmentation pass rather than treating zero-shot masks as ground truth. SAM 2 or an equivalent promptable segmentation model may propose masks, but accepted exclusions must be recorded in `feature_evidence.json` or a versioned exclusion contract.

Do not apply the same exclusion mask to every pipeline stage. A chair can help camera alignment if it is static across views, but it must still be excluded from architectural plane fitting. Conversely, a person or moving cloth should normally be excluded from both alignment and geometry. This separation prevents temporary objects from polluting the room shell while preserving useful visual correspondences.

### Standing execution-step format

Whenever an execution step is proposed or requested, describe it with these fields before running it:

- **Pipeline position:** `Step N of 10`;
- **Step:** one small executable action;
- **Why:** the problem this step solves;
- **Impact on chain:** what later work this step enables or constrains;
- **Expected input:** exact files, folders, parameters, and environment;
- **Expected output:** exact files/artifacts and observable result;
- **Verification:** deterministic checks and human inspection required;
- **Decision:** proceed, revise, or stop based on the result.

Do not begin a later step until the current step has a runnable result and a written verification note, unless the user explicitly overrides the phase gate.

### Try 3 ten-step pipeline

1. **Step 1 of 10 — Audit and freeze:** verify the photo bundle and freeze hashes.
2. **Step 2 of 10 — Exclusion masks:** remove movable/temporary evidence from structural reconstruction while preserving architectural evidence.
3. **Step 3 of 10 — Dense alignment:** estimate a shared camera/depth frame with the Colab GPU adapter.
4. **Step 4 of 10 — Architectural shell fitting:** fit connected floor, ceiling, wall, junction, door, window, false-ceiling, recess, and extension geometry.
5. **Step 5 of 10 — Photo reprojection validation:** project the fitted shell into source images and correct boundary disagreements.
6. **Step 6 of 10 — Interior feature fitting:** add evidence-backed attached and movable features as separate primitives with confidence.
7. **Step 7 of 10 — Neutral browser geometry:** render the editable room locally without depending on materials or cloud services.
8. **Step 8 of 10 — Existing-room visual twin:** optionally train/export a Gaussian Splatting view of the captured room appearance.
9. **Step 9 of 10 — Future-design render:** optionally render one parametric renovation component through Blender and constrained image enhancement.
10. **Step 10 of 10 — Stage and quantity output:** serialize the stage snapshot, component relationships, bill of materials, and exportable result.

### Try 3 execution status

Step 1, capture audit, is complete. `scripts/audit_capture.py` produced `data/runs/room_001/output_try3/capture_report.json`, `frozen_manifest.json`, `coverage_graph.png`, and per-image coverage overlays. All 18 images decoded, no deterministic quality or duplicate blocker was found, but the ORB overlap graph is fragmented into components `[11, 4, 1, 1, 1]`. The recorded decision is `proceed_with_limitations`; the next step is a segmentation/exclusion pass followed by dense MASt3R/DUSt3R alignment. Alignment must test whether the disconnected low-level graph can be replaced by a usable common camera/depth frame, while structural fitting must exclude temporary movable objects. See `docs/verification/room_001_try3_capture_audit.md`.

Step 2, exclusion and structural masks, is complete. `scripts/segment_room_features.py` and `scripts/build_exclusion_masks.py` produced per-image evidence, registration masks, structural masks, exclusion overlays, and `exclusion_evidence.json`. Strict mode excludes nine detected movable regions—bed, table, chair, TV, media console, and blinds—from both registration and structural fitting, while preserving doors, windows, false ceiling, TV panel, bookshelf, and other attached evidence. Thirty-seven ambiguous regions remain review-required. No people, pets, clothing, or loose clutter were automatically detected, so no such regions were hallucinated or erased. The recorded decision is `proceed_with_review_required`; the next step is MapAnything Apache dense alignment with strict masks applied. See `docs/verification/room_001_try3_exclusion_masks.md`.

Step 3 is complete. The M4 environment has no PyTorch/CUDA/MASt3R/DUSt3R runtime, so dense alignment ran through the Colab GPU worker. `scripts/run_mapanything.py` and `notebooks/mapanything_room_001_colab.ipynb` used the Apache-compatible `facebook/map-anything-apache` model and exported camera/depth/confidence evidence. The original 61 MB transport archive exceeded the browser upload quota, so `scripts/package_try3_alignment_input.py --max-side 1600 --jpeg-quality 86` created a 4.6 MB compact transport archive without modifying the source photos. The Tesla T4 run processed all 18 images in 192.428 seconds and retained 3,448,573 points after structural masks. Outputs are under `data/runs/room_001/output_try3/alignment/`. Status is `proceed`; the next step is connected architectural plane fitting with explicit coordinate/scale validation. See `docs/verification/room_001_try3_dense_alignment_adapter.md` and `docs/decisions/try3_alignment_provider.md`.

Step 4 is complete. `scripts/fit_architectural_shell.py` converted the alignment evidence into a connected relative-scale shell with floor, ceiling, four wall faces, four approximate lifted opening candidates, and a bounded false-ceiling tray. The fitted dimensions are approximately `5.686 x 5.800 x 2.330` model units. The floor fit is weaker than the ceiling fit, so all shell confidence remains explicit. `docs/verification/room_001_try3_shell_fit.md` records the result. Step 5 generated 18 pixel-to-shell evidence overlays. Mean coarse floor agreement is `0.7893`, ceiling agreement `0.8778`, and wall agreement `0.4924`; the decision is `proceed_with_review_required`, with wall labels/openings carried forward as uncertain. See `docs/verification/room_001_try3_reprojection_validation.md`.

Step 6 is complete. `scripts/fit_interior_features.py` lifts eight visible feature categories into separate primitives and keeps bed/table/chair marked movable. The first raw lift was rejected because coarse masks made implausibly large boxes; the corrected run uses the earlier evidence-backed Try 2 primitives as bounded, scaled geometry priors while retaining raw lifted bounds. `dark_rect_candidate` and `storage_cabinet_candidate` remain review-required. See `docs/verification/room_001_try3_interior_feature_fit.md`. The next step is a neutral browser geometry viewer using the saved Try 3 `room_model.json`.

Step 7 is complete. `scripts/write_try3_geometry_viewer.py` writes a self-contained neutral WebGL viewer from the saved Try 3 model. The browser smoke test passed over local HTTP: six shell faces, nine feature primitives, four optional opening markers, inside-room and four wall presets, and shell/feature/opening toggles are visible. Wall-mounted features use a separate viewer depth pass so they remain inspectable without changing the model geometry. See `docs/verification/room_001_try3_neutral_geometry_viewer.md`. The next step is an optional existing-room visual twin, kept separate from the structured model.

Step 8 is complete. `scripts/build_colored_visual_twin.py` converted the aligned depth evidence and original source-photo colors into a deterministic 180,000-point appearance-only visual twin from 3,655,008 source points across all 18 images. `scripts/write_visual_twin_viewer.py` produced `data/runs/room_001/output_try3/visual_twin.html`; the browser smoke test loaded it over local HTTP and displayed the point count and explicit visual-evidence-only label. This branch preserves movable objects for appearance inspection but never modifies `room_model.json` or structured feature placement. It is a colored point cloud, not Gaussian Splatting and not a photorealistic material solution. See `docs/verification/room_001_try3_visual_twin.md`. The next step is a bounded future-design render and final export packaging.

Step 9 is complete. `scripts/write_future_design_viewer.py` created a separate `design_spec.json` and `future_design.html` with one conceptual TV-panel component attached to `wall_south`. The browser smoke test showed the conceptual-design label and ten total features, while `room_model.json` remained unchanged. Blender was not available, so this is a WebGL geometry preview rather than a photorealistic render; material and construction details remain unresolved. See `docs/verification/room_001_try3_future_design.md`.

Step 10 is complete. `scripts/export_try3_bundle.py` produced `data/runs/room_001/output_try3/export_bundle.json` with a stage snapshot, structured-model counts, attached-versus-movable feature relationships, visual-evidence provenance, a clearly non-procurement BOM placeholder, and SHA-256 hashes for the eight key artifacts. Try 3 is complete as a geometry-first POC export. See `docs/verification/room_001_try3_export_bundle.md`.

## Try 3 viewer correction after visual rejection

The first Try 3 browser render is rejected. Visual inspection showed disconnected walls, a false-ceiling tray outside the room, and feature primitives spilling into empty space. The cause was a coordinate-frame bug in `scripts/fit_architectural_shell.py`: normalized shell vertices were translated by the alignment bounds a second time, while lifted features used the normalized frame directly.

The `model_point()` transform has been corrected and the shell, feature model, neutral viewer, visual twin, future-design viewer, and export bundle were regenerated. The corrected model has six connected shell faces, nine contained feature primitives, and a false-ceiling tray bounded inside the ceiling. The hard containment check passes. Reprojection is still marked `review_required` for the independent wall-alignment limitation; the earlier floating geometry was a renderer/model-coordinate defect and is no longer accepted. See `docs/verification/room_001_try3_geometry_coordinate_fix.md`.

## Try 3 labels and non-essential filtering

The neutral viewer now projects labels for shell surfaces, openings, false ceiling, TV panel, television, media console, bookshelf, and other modeled features. The structured model explicitly marks `bed`, `room_chair_group`, and `projector_table` as `structural_essential: false` with `filter_disposition: exclude_from_structure`. They are hidden by default in the clean architectural view, can be toggled for optional visual inspection, and receive a visible `non-essential` label. This preserves movable-object evidence without allowing it to masquerade as room geometry. Verification is recorded in `docs/verification/room_001_try3_labels_and_nonessential_filter.md`.

## Try 3 debug and navigation viewer

The neutral viewer now includes a right-side per-object debug list for all six surfaces, nine features, and four openings. Each checkbox independently controls geometry and its label, with enable-all/disable-all actions. Navigation includes inside, four wall, four corner, and top presets, plus W/A/S/D movement, Q/E vertical movement, arrow-key look, mouse drag orbit, scroll zoom, and reset. Verification is recorded in `docs/verification/room_001_try3_debug_navigation_viewer.md`.

## Try 3 human feedback export

The debug viewer now adds per-object `wrong` checkboxes and free-text comments, plus general notes and local `.txt`/`.json` export. The JSON keeps stable room-model IDs, visibility, wrong status, comments, camera view, and timestamp so returned feedback can drive root-cause analysis without relying on screenshots alone. This feedback never mutates the reconstruction model automatically. Verification is recorded in `docs/verification/room_001_try3_human_feedback_export.md`.

## Try 3 applied human feedback

`scripts/apply_human_feedback.py` can apply `/Users/axstormx/Downloads/room_001_feedback.txt` to an isolated analysis copy. Per the user's correction, the active Try 3 render was restored to its pre-feedback state; no feedback-driven geometry replacement is accepted yet. The feedback is now treated as diagnostic evidence for the root-cause plan in `docs/decisions/try3_feedback_root_cause_and_improved_pipeline.md`.

## Try 3 raw segmentation review

`scripts/write_segmentation_review.py` produces `data/runs/room_001/output_try3/segmentation_review.html`, a non-mutating gallery showing all source photos beside all currently recorded evidence categories, with confidence, generation method, and explicit per-image evidence status. The legacy bundle has one door polygon, two window polygons, and one blinds polygon across 18 images; this is a diagnostic limitation, not a successful generalized opening detector. This is the required human validation gate before any evidence may be lifted into 3D. See `docs/verification/room_001_try3_segmentation_review.md` and `docs/verification/room_001_try3_segmentation_rework.md`.

## Generalization rule for segmentation and reconstruction

The current room is an evaluation case, not a source of hardcoded production rules. Do not add image-name checks, room-specific normalized polygons, fixed object coordinates, or manually tuned dimensions to make room 001 look better. The existing `HINTS` table in `scripts/segment_room_features.py` is retained only as a transparent legacy baseline for measuring the review tooling; it is not an acceptable generalized segmentation solution and must not be extended.

The generalized path is:

1. run a category-aware segmentation/proposal method on every image;
2. expose masks, boundaries, confidence, and provenance for every image, including explicit `not_detected` and `not_run` states;
3. validate masks with deterministic shape/edge/visibility checks and multi-view consistency;
4. require human correction or rejection for uncertain evidence;
5. lift only accepted, cross-view-supported evidence into geometry.

A room-specific correction may be stored only as a review fixture or human feedback record. It must not change the production inference path or silently alter the structured model.

## Try 3 generalized segmentation rework

The legacy `scripts/segment_room_features.py` hint table is frozen as a diagnostic baseline and must not be extended. The generalized replacement is `scripts/run_semantic_segmentation.py` with the Colab execution adapter `notebooks/semantic_segmentation_colab.ipynb`. It processes every image in an input folder, emits model-backed evidence or explicit `not_detected` states, and never changes `room_model.json` directly.

The first checkpoint candidate is `Intel/dpt-large-ade`, used for POC evaluation only until its checkpoint and dataset terms are fully recorded. Semantic masks remain proposals: multi-view association, opening validation, human review, and architectural fitting are required before geometry promotion. Renovation-specific classes such as false-ceiling trays and TV-panel layers must not be added through room-specific coordinates; they require a generalized model, a separately licensed promptable backend, or human-reviewed annotations.

## Development review workflow

Human review is not a user-story feature. It is an internal evaluation harness used by the developer during the POC. Review checkpoints must cover capture, exclusions, segmentation, alignment, instance association, view selection/fusion, structured geometry, reprojection, validation, and export. Each checkpoint produces a concrete artifact, a review question, and a machine-readable decision: `unreviewed`, `accept`, `revise`, or `block`.

`scripts/write_development_review.py` writes `development_review.html` and `development_review.json` for a run. The dashboard links to available artifacts, marks missing stages as `not_implemented`, and exports `development_review_feedback.json`. Feedback may change generalized model prompts, thresholds, confidence calibration, fusion, or validator rules. It must never become an image-name branch, fixed polygon, room-specific coordinate, or silent geometry override.

Step 5 now has an evidence-only implementation in `scripts/associate_instances.py` and a focused review page from `scripts/write_instance_association_review.py`. If multi-view tracks are not trustworthy, stop before fusion and review whether the cause is segmentation, alignment, or both.
