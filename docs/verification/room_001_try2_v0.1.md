# room_001 Try 2 v0.1 findings

Date: 2026-12-20

## Finding

The structured geometry slice successfully produced a browser-renderable 3D room model from the frozen 18-photo bundle. The output contains an approximate room shell with floor, ceiling, walls, openings, and separate feature primitives for the TV panel, television, media console, bed, bookshelf, and table.

This is the first useful geometry milestone. It is materially more useful for renovation work than the previous dense VGGT point cloud because surfaces have stable IDs and can be edited independently.

## Current output

- Viewer: `data/runs/room_001/output_try2/viewer.html`
- Model: `data/runs/room_001/output_try2/room_model.json`
- Preview: `data/runs/room_001/output_try2/room_model_preview.png`
- Evidence overlays: `data/runs/room_001/output_try2/evidence_overlays/`

## Limitations

- Scale and dimensions are approximate.
- False-ceiling geometry is represented only by the coarse ceiling hypothesis and must be modeled explicitly.
- Object boundaries are not yet segmented and associated across all views.
- Hidden surfaces are uncertain.
- The current evidence pass is deterministic/semi-automatic rather than learned semantic segmentation.
- Materials have intentionally not been applied yet.

## Decision

**proceed** to the semantic object and architectural feature evidence slice. Material approximation is deferred until the segmentation overlays pass human inspection.
