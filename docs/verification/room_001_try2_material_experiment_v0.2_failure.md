# room_001 Try 2 — material experiment v0.2 failure

Date: 2026-12-20

## Decision

**failed — do not accept**.

The v0.2 material pass looked artificial and visually flat. It also violated the verification boundary by using the user's verbal description to choose material zones instead of deriving those zones independently from the source photographs.

## Root causes

- The renderer uses a simple 2D canvas with clipped procedural strokes, not a physically based 3D material pipeline.
- There are no source-derived texture patches, normal maps, roughness maps, lighting response, or perspective-correct texture projection.
- The v0.2 TV-wall split was introduced from a verbal description and must not be treated as evidence-backed truth.

## Source-photo observations for the next experiment

The source photos independently show:

- dark charcoal wall surfaces and dark wardrobe/door surfaces;
- a light vertical fluted-wood TV-wall background;
- a light white marble-look slab around the TV;
- a light marble-look lower console;
- beige woven roller blinds;
- light large-format floor tile;
- warm white ceiling and cove lighting.

These observations are evidence for the next experiment, not instructions copied from the user's description.

## Next material pipeline

Use source-photo crops as evidence-backed texture references, map them to the appropriate structured surfaces, and render them with a real WebGL/Three.js material path that supports texture, roughness, and lighting. The user's verbal description should be used only as a post-render verification criterion.
