# Room 001 Try 3 — Debug visibility and navigation viewer

## Change

The neutral geometry viewer now has a right-side debug panel and game-like inspection controls.

## Debug panel

Every surface, feature, and opening has its own checkbox. Toggling an item updates both its geometry and its label. `enable all` and `disable all` provide quick isolation checks. Non-essential movable objects remain individually identifiable and start disabled according to the model contract.

## Navigation

The viewer provides inside, four wall, four corner, and top-down presets. It also supports:

- W/A/S/D: move through the room;
- Q/E: move up/down;
- arrow keys: orbit/look;
- mouse drag: orbit;
- scroll wheel: zoom;
- R/reset: return to the inside-room view.

## Verification

- Browser smoke test exposed all 6 surfaces, 9 features, and 4 openings in the debug list.
- Unchecking the TV-panel row removed its geometry and label.
- Clicking the SW corner preset changed the view state to `South-west corner`.
- The viewer compiled and loaded from the existing local HTTP server.

## Decision

`proceed`. This is now the inspection/debug viewer for the structured geometry milestone.
