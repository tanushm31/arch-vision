# room_001 Try 2 — interior wall camera presets

Date: 2026-12-20

## Goal

Let a user inspect the model from inside the room and view each wall directly, rather than being limited to an exterior orbit angle.

## Result

The browser viewer now has five camera presets:

- Inside room;
- South wall / TV wall;
- North wall / back wall;
- East wall / right wall;
- West wall / left wall.

The compass convention is explicit in the viewer: the TV/front wall is treated as South, the back wall as North, the right wall as East, and the left wall as West. The default camera starts inside the room. The user can still orbit, pan, and zoom after selecting a preset.

## Implementation checks

- Viewer JavaScript syntax check passed.
- Preset buttons and camera targets are embedded in the self-contained `viewer.html`.
- Material rendering remains enabled on the interior views.
- Geometry and material assignments are unchanged by camera selection.

## Limitation

The compass labels are a POC convention because the photo bundle has no surveyed geographic orientation. They can be renamed or calibrated later without changing geometry.

## Decision

**proceed**. Interior inspection is now available; keep the camera system as the base for wall selection and later material/component editing.
