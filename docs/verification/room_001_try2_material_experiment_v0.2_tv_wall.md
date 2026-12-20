# room_001 Try 2 — material experiment v0.2 TV wall correction

Date: 2026-12-20

## Finding

The v0.1 material view looked vanilla because the browser renderer still used each primitive's old geometry RGB value as the face base colour. The material catalogue colours were present in metadata but were not controlling the visible fill strongly enough.

## Correction

The renderer now uses the assigned material's `base_color` and then adds deterministic grain, marble veining, tile grout, fabric weave, glass reflection, or blind slats on top of the 3D face.

The TV wall was also split into three material zones:

1. Main TV panel wall — grey marble-look stone.
2. Smaller board directly behind the TV — light brown wood/marble-look finish.
3. Lower media console/drawer shelf — matte brown wood/marble-look finish.

This is represented by the additional `tv_back_board` feature and does not alter the room shell.

## Checks

- 14 material classes and 25 target assignments generated.
- `tv_panel`, `tv_back_board`, and `media_console` resolve to distinct material IDs.
- Geometry and geometry confidence remain unchanged.
- Python compilation and viewer JavaScript syntax checks pass.
- The updated viewer was opened locally in Chrome.

## Limitation

This remains a procedural approximation. It is visually more specific and less flat than v0.1, but it is not an exact photograph-derived finish or a physically calibrated PBR material.

## Decision

**proceed** to interactive material overrides and optional photo-colour sampling after visual review of this corrected TV-wall pass.
