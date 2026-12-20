# room_001 Try 2 — Structured geometry verification

Date: 2026-12-20

## Goal

Produce a browser-renderable, geometry-first room representation from the existing 18 room photographs. The output prioritizes a coherent architectural shell over dense texture reconstruction.

## Command

```bash
python3 scripts/build_room_model.py data/runs/room_001/input data/runs/room_001/output_try2
```

## Result

The command completed locally in 2.745 seconds and wrote:

- `room_model.json`: schema-versioned structured room shell;
- `room_model_preview.png`: static shell preview;
- `viewer.html`: self-contained browser viewer;
- `evidence_overlays/`: line-candidate overlays for all 18 input images;
- `reconstruction_metadata.json`: output counts, runtime, and limitations.

The model contains 12 shell surfaces, 3 openings, and 6 approximate interior features. It uses relative dimensions of 5.6 m × 4.8 m × 2.8 m as a photo-supported hypothesis, not a measurement claim.

## Human verification

The static preview renders a recognizable room-shell hypothesis with separate floor, ceiling, wall segments, openings, TV panel, television, media console, bed, bookshelf, and table primitives. The front TV-wall evidence is visibly supported by `image_018.jpg`; the side-room evidence is supported by `image_001.jpg` and `image_009.jpg`.

## Limitations

- The local environment has OpenCV but no installed learned segmentation runtime, so this first slice uses deterministic line evidence and explicit parametric fitting.
- Feature and wall dimensions are approximate and relative-scale.
- Hidden surfaces are not reconstructed from unsupported evidence.
- The result is a structured geometry hypothesis, not a surveyed architectural model.

## Decision

**proceed** to replace the evidence detector with a learned multi-view/segmentation backend while preserving `room_model.json`. The browser and structured geometry contract are now available for that backend.
