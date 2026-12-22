# Room 001 Try 3 — Human feedback export

## Change

The debug viewer now supports structured human review of every rendered object.

Each object row contains:

- a visibility checkbox;
- a `wrong` checkbox;
- a free-text comment field.

The viewer also has general notes and an `export feedback (.txt + .json)` button.

## Export contract

The JSON export contains `room_id`, timestamp, current camera view, general notes, and one item per surface, feature, and opening with stable ID, visibility, wrong status, and comment. The text export is a readable summary suitable for sending back with a review message.

## Verification

- Browser loaded all 6 surfaces, 9 features, and 4 openings with per-object controls.
- Marking TV panel wrong changed its scene label to `WRONG · TV panel` and its row to checked.
- The generated viewer passes Python compilation and extracted JavaScript syntax validation.
- Export is implemented as local browser downloads; no server or model file is modified.

## Decision

`proceed`. Human review can now be returned as a stable text/JSON artifact for root-cause analysis and the next reconstruction iteration.
