# Room 001 Try 3 — instance association gate

Pipeline position: Step 5 of 10 — cross-image instance association.

## Implementation

`scripts/associate_instances.py` lifts each non-structural evidence polygon into aligned 3D points, computes deterministic 3D centroids/AABBs plus a masked HSV appearance histogram, and scores same-category observations across different images. Only pairs above the configured threshold are merged; near-threshold pairs remain ambiguous. The output is evidence-only and does not modify `room_model.json`.

`scripts/write_instance_association_review.py` creates `instance_association_review.html` so the developer can inspect each track and its source photographs before view selection or fusion. The review page copies the referenced source photos into `output_try3/review_images/` and draws the proposed normalized polygon over each photo. This keeps the review self-contained when opened through the local browser server and prevents broken links to the run's input directory.

## Verification

- 55 observations survived the current structural masks and alignment lookup.
- 46 proposed tracks were created.
- 11 pair candidates remain ambiguous.
- 6 tracks contain more than one observation, but none of those multi-observation tracks is non-ambiguous.
- The output is deterministic: repeated execution produced SHA-256 `33b5bd83a700cfc5bb91e329e35bc8162b32ac6fefdab029ef62e7734ecb21ba`.
- No `room_model.json` or browser geometry artifact was regenerated.
- The review page was browser-tested by selecting `window_005`; `image_001.jpg` rendered with its pink proposed window polygon. It embeds/copies 16 referenced source photos and reports no missing image assets.
- The review page now displays separate same-category candidate tracks together. Selecting `window_005` displays `window_019` as a comparison candidate, making a missed merge visible instead of hiding it behind two separate clicks.
- Photo previews now preserve each source image's natural aspect ratio before drawing the normalized polygon. This removes black side bars and keeps the proposed mask aligned with the source pixels.
- The browser review is now a two-pane inspector: the left track navigator scrolls independently, while the right pane opens the selected track, same-category comparison candidates, and ambiguous pair table. The page exposes the active merge threshold (`0.58`) and ambiguous band (`0.50–0.58`) and explains that clear non-matches are hidden from the pair table by design.

## Decision

`block_before_fusion`. The association algorithm is runnable, but the current evidence/alignment combination does not yet produce trustworthy multi-view tracks for the architectural features we care about. The developer must review the association page and determine whether the issue is primarily bad 2D masks, bad alignment, or both. Do not fuse these tracks into geometry until that review is complete.
