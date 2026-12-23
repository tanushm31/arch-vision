# Generalizing the architect and validator

Room 001 is one development room. Its camera checks can disprove a fit here. They cannot establish how well a new household will work. The following is a plan. The current scripts implement individual experiments, and there is no multi-home benchmark yet.

## What one room should produce

1. Recover camera groups, visible surfaces and uncertainty. Keep competing wall layouts, including offsets, recesses and nonrectangular footprints. Flag disconnected views. Work in relative units unless scale is independently available.
2. Propose assemblies from observed relationships. For each family expose a common interface for eligible supports, fitted parameters, predicted visible boundaries, physical constraints and an explicit absence option. Examples include open shelving versus closed storage, separate windows versus a continuous opening with multiple shutters, plain versus tray ceilings and panels with or without attached cabinets. Include simpler alternatives. A regular grid may suggest another compartment but cannot supply a vote for it.
3. Fit on a subset of viewpoints. Group nearby poses and near-duplicates. Check competing fits on the same visible regions, using projected edges, foreground masks, frame crops and depth ordering. Compare with shifted controls and a simpler model. Penalize complexity. Treat collisions and unsupported contact separately from image agreement. Reject or keep alternatives when evidence disagrees. A fallback can appear as a clearly marked preview only.
4. Store observed, fitted, assumed, rejected and missing details separately. Save source view IDs, visibility, competing scores and the reason for each decision. Keep model parameters independent of materials, names and reviewer comments. If ambiguity persists, eventually rank extra views by which unresolved boundaries would become visible. The present experiment needs no recapture.

## How to test Indian homes

- Start with a permission-cleared pilot across different households. Deliberately include apartments and independent homes, urban and rural settings, several regions, new and older construction and lived-in rooms. Sample living rooms, bedrooms, kitchens and passages. Include plain ceilings, beams, lofts above doors, grilles, curtains, built-ins, narrow spaces, reflective surfaces, partial-height partitions and open plans. Include examples without the target objects to measure invented features.
- Vary phone, field of view, portrait and landscape, low light, clutter and coverage. Record gaps in the sample matrix. Use consent, access controls and retention rules for private photos. Keep photographs outside Git.
- Split by **home** before tuning, with related units or repeated layouts from one project grouped together. Keep validation and blind test homes separate. Also reserve a regional or device group for stress testing. Perform at least one unseen second-room run before making any transfer claim. A second room alone still cannot demonstrate broad coverage.
- On an annotated subset record visible outlines, identity across views, occlusions, physical relationships and unknowns. Ask independent reviewers to reconcile disagreements. Use measurements on a separate consenting evaluation subset if reporting dimensional accuracy. No measurement is required as a product input.
- Report per-home and per-family precision, recall, false additions, abstention rate, coverage, median and high-percentile boundary error normalized by image size, control gain, intersections and contact failures. Separate fit views, viewpoints withheld from **all** fitting, and unseen homes. Break results down by capture and housing group, include sample sizes and uncertainty, and report the worst groups alongside averages. Count failed or skipped rooms in coverage.
- Freeze thresholds and release criteria on development data before opening the blind set. Compare with the prior version on identical inputs. Require a measurable benefit without hiding missed features, new collisions or subgroup regressions. Otherwise keep the simpler variant, flag uncertainty or collect targeted cases. Once a failure informs changes, move that example to regression tests and refresh the blind set.

## Operating at larger scale

Cache transforms, masks and calibration by content and model version. Bound camera pairing by visual overlap. Fit local candidates in their supporting surface coordinates, then check shared constraints across the room. Batch GPU evidence jobs separately from deterministic CPU checks. Version every artifact and run the same CLI per manifest. Track time, memory and failure rate per room. Start with offline batch evaluation. Add infrastructure only when measured bottlenecks justify it.

**Current blocker** — the preview still assumes a rectangular shell and the recovered calibration drifts on some views. Resolve those issues before extending the eligible room types or making an accuracy claim.
