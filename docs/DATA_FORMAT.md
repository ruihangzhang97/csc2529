# Evaluation data contract

`evaluation/dataset.py` loads a converted uniform dataset. A benchmark root contains
one directory per scene, named `<dataset>_<five-digit scene ID>`:

```text
ho3d_00001/
  scene_meta.json
  frame_meta.json
  prompt_meta.json
  meta/0000_meta.json
  color/0000_color.png
  depth/0000_depth.png
  mask/0000_mask.png
```

`scene_meta.json` supplies `dataset`, `scene_name`, 3×3 camera matrix `K`,
`image_width`, `image_height`, `depth_scale_to_meters`, `n_frames`, and `objects`
(a dictionary keyed by string object IDs). Optional mesh metadata is read only when
needed. Each `meta/NNNN_meta.json` contains `objects[object_id].R` (3×3) and `.t`
(length 3). Poses transform object coordinates into camera coordinates; translations
are in metres. Depth images are scaled by `depth_scale_to_meters`.

`frame_meta.json` is required for inference and contains `reference_obj_id` and
`top_windows[0]` with `anchor_frame` and `end_frame`. Its window must agree with
the selected evaluation window JSON.

`prompt_meta.json` contains matching `pixel_coordinates` and `object_coordinates`
arrays. The benchmark runner tracks the first `--num_queries` (default 4) pixels, or the points
given with `--query_points`; missing points are filled with placeholders. The scorer uses each query's
object-space coordinate (stored in the prediction row, else entry `query_idx` of `object_coordinates`) when computing
translation and reprojection error.
Inference also needs images and its scene metadata; scoring saved poses only needs
scene/frame metadata, camera intrinsics and the query coordinate.

Window JSONs contain `dataset`, `window_size`, and `scenes`, each with `scene_id`
and `top_windows[0].anchor_frame`. Use the packaged stride-1 49-frame windows.
The scorer accepts prediction rows of this shape:

```json
{"scene_name": "ho3d_00001", "obj_id": 1, "frame_idx": 0, "query_idx": 0,
 "pose_4x4": [[1,0,0,0],[0,1,0,0],[0,0,1,1],[0,0,0,1]]}
```

`query_idx` (default 0) and an optional `object_coordinate` (3 numbers, object frame) identify the query that produced the row.

`frame_idx` is a raw-frame offset from the window anchor, not an absolute scene
frame. `pose_4x4` must be finite and in the same coordinate system and metric units
as ground truth. Duplicate scene/object/query/frame rows are rejected so query results
cannot silently overwrite each other. Unknown scenes, missing metadata and empty
runs fail explicitly. At least three predicted frames are needed per sequence;
partial sequences can still be scored, so compare prediction coverage before
comparing runs. The scorer averages per-sequence means equally and does no global
trajectory alignment. Missing reprojection inputs yield a null 2D score.

`scripts/smoke_test.py` generates a minimal scoring-only fixture with a nonzero
window anchor, three predicted frames and object ID zero. It intentionally contains
no images and cannot be used for model inference or training.
