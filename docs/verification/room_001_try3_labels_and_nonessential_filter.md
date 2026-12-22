# Room 001 Try 3 — Labels and non-essential filter

## Change

The neutral geometry viewer now projects labels into the browser view for shell surfaces, openings, and modeled features. It also exposes the structural filter decision instead of silently rendering every detected box as architectural geometry.

## Labels

The viewer labels the false ceiling, walls, door, windows, blinds, TV panel, television, media console, bookshelf, bed, chair group, and table when their corresponding visibility controls are enabled. Labels can be turned off independently.

## Filter decision

The following movable objects are marked in `room_model.json` as:

- `structural_essential: false`;
- `filter_disposition: exclude_from_structure`.

They are hidden by default in the clean architectural view and can be shown with a toggle carrying a `non-essential` label:

- bed;
- chair group;
- table.

They remain separate visual features and are not deleted from the evidence branch.

## Verification

- The model contract contains exactly three non-essential features: `bed`, `room_chair_group`, and `projector_table`.
- Browser smoke test showed architectural labels including TV panel, door, media console, television, window, blinds, and false ceiling.
- Enabling the non-essential toggle showed chair group and table with `non-essential` badges.
- The refreshed future-design viewer and export bundle contain the updated model metadata.

## Decision

`proceed`. The clean room view now distinguishes architectural structure from movable/temporary scene objects while preserving the latter for optional visual inspection.
