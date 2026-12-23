# Try 4 decision record

Close Try 3 as a failed generalized reconstruction. Keep the raw photographs and MapAnything maps for diagnosis. Preserve the old render for comparison.

Room 001 had 54 fixed bands, 36 generic dark rectangles and 20 manual hints among 110 regions. No learned masks entered the active model. Image 14 received TV hints and no window. The two window tracks were singletons with no prime-view selection. Geometry bypassed tracks and scaled eight older primitives. The mask score was unrelated to the accuracy of those placements.

Of 3,448,573 previously retained samples, 204,896 were zero triples. The adapter resized whole masks onto cropped maps. A preliminary matched-feature test on photos 17 and 18 reduced median disagreement from 0.311 to 0.059 model units with approximate cropping. A split-view normal diagnostic suggested roughly 44 degrees of disagreement with the old shell axes. These are diagnostic observations, never tuning targets. The original fit used spread instead of wall normals. Surface proximity to the resulting box failed to test camera projection.

Try 4 separates calibrated observations, surface hypotheses, instance identity, view choice, attached assemblies and validation. Reject unsupported geometry. Never use the old model to fill a gap. Orientation, scale and appearance require separate evidence.

The legacy cloud checkout was unpinned. Reconstruct the documented no-intrinsics resize and center crop from [MapAnything preprocessing](https://github.com/facebookresearch/map-anything/blob/main/mapanything/utils/cropping.py) and check against the saved maps. Treat transforms as recovered. Future exports must persist model revision, image identity, processing transforms, validity, intrinsics and poses directly.

## Step 4 model decision

Use local inference through [Transformers](https://github.com/huggingface/transformers) under Apache 2.0. The [UPerNet ConvNeXt Tiny checkpoint](https://huggingface.co/openmmlab/upernet-convnext-tiny) is tagged MIT and provides ADE20K semantic labels. [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) and [SAM 2.1 Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny) are tagged Apache 2.0. These are local feasibility experiments only. Recheck training data rights and notices before distribution. Hugging Face hosts public weights. No hosted inference or room data uploads. Pin revisions and load only safetensors with built-in model classes.
