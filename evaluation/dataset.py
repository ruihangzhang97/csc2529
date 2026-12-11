"""Loader for one object in one scene of the "uniform" benchmark format.

A scene directory holds scene_meta.json, color/, depth/, mask/ and meta/ (per-frame
GT poses). UniformDataset exposes a window of n_frames frames (starting at
anchor_frame, spaced by stride) for a single object id. Poses are 4x4 camera-from-object
transforms; translations and depth (after depth_scale_to_meters) are in meters.
"""
import json
import numpy as np
from pathlib import Path


class UniformDataset:
    """Frame-window accessor (images, masks, GT poses, mesh info) for one object in one scene."""
    def __init__(
        self,
        scene_dir: str,
        obj_id: int,
        anchor_frame: int = 0,
        n_frames: int = 29,
        stride: int = 1,
        depth_source: str = "gt",
    ):
        """Read scene_meta.json, optionally calibrate DA3 depth, and validate the requested window.

        Raises KeyError if obj_id is absent from the scene, and ValueError if the window runs past
        the scene length or the object is missing from any frame of the window.
        """
        self.scene_dir = Path(scene_dir)
        self.obj_id = obj_id
        self.anchor_frame = anchor_frame
        self.n_frames = n_frames
        self.stride = stride
        self.depth_src = depth_source
        self.da3_scale = 1.0

        with open(self.scene_dir / "scene_meta.json") as f:
            self.scene_meta = json.load(f)

        self.dataset_name = self.scene_meta["dataset"]
        self.scene_name = self.scene_meta["scene_name"]
        self.K = np.array(self.scene_meta["K"], dtype=np.float64)
        self.imw = self.scene_meta["image_width"]
        self.imh = self.scene_meta["image_height"]
        self.depth_scale_to_meters = self.scene_meta["depth_scale_to_meters"]
        self.source_frame_map = self.scene_meta.get("source_frame_map", {})

        # For DA3 (monocular) depth, estimate one global scale on the anchor frame: the median
        # ratio GT/DA3 over pixels valid in both. Stays 1.0 if fewer than 100 valid pixels.
        if depth_source == "da3":
            import cv2
            self.depth_dir = self.scene_dir / "da3_depth"
            gt_path = self.scene_dir / "depth" / f"{anchor_frame:04d}_depth.png"
            da3_path = self.depth_dir / f"{anchor_frame:04d}_depth.png"
            if gt_path.exists() and da3_path.exists():
                gt = (
                    cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float64)
                    * self.depth_scale_to_meters
                )
                da3 = (
                    cv2.imread(str(da3_path), cv2.IMREAD_UNCHANGED).astype(np.float64)
                    * self.depth_scale_to_meters
                )
                valid = (gt > 0) & (da3 > 0)
                if valid.sum() > 100:
                    self.da3_scale = float(np.median(gt[valid] / da3[valid]))
        else:
            self.depth_dir = self.scene_dir / "depth"

        if str(obj_id) not in self.scene_meta["objects"]:
            raise KeyError(f"obj_id {obj_id} not in scene {self.scene_name}")
        self.obj_info = self.scene_meta["objects"][str(obj_id)]

        # Window frame ids: anchor_frame, anchor_frame+stride, ... (n_frames entries).
        self.frame_ids = [anchor_frame + i * stride for i in range(n_frames)]
        if max(self.frame_ids) >= self.scene_meta["n_frames"]:
            raise ValueError(
                f"Window [{self.frame_ids[0]}, {self.frame_ids[-1]}] exceeds scene length"
            )

        # Eagerly load per-frame meta for the whole window so missing objects fail early.
        self.meta_cache = {}
        for fid in self.frame_ids:
            fmeta = self.load_frame_meta(fid)
            if str(obj_id) not in fmeta["objects"]:
                raise ValueError(
                    f"obj {obj_id} missing from frame {fid} in {self.scene_name}"
                )

        self.init_mesh = None

    def load_frame_meta(self, frame_id: int) -> dict:
        """Return the parsed meta/<frame>_meta.json for a uniform frame id (cached)."""
        if frame_id in self.meta_cache:
            return self.meta_cache[frame_id]
        path = self.scene_dir / "meta" / f"{frame_id:04d}_meta.json"
        with open(path) as f:
            meta = json.load(f)
        self.meta_cache[frame_id] = meta
        return meta

    def idx_to_frame_id(self, idx: int) -> int:
        """Map a window-relative index (0..n_frames-1) to the absolute uniform frame id."""
        return self.frame_ids[idx]

    def source_to_uniform(self, source_frame_id) -> int:
        """Map a frame id of the original source dataset to the uniform frame id (via source_frame_map)."""
        return self.source_frame_map[str(source_frame_id)]

    def get_color(self, idx: int) -> np.ndarray:
        """Return the RGB image (H, W, 3, uint8) for window index idx."""
        import cv2
        fid = self.idx_to_frame_id(idx)
        bgr = cv2.imread(str(self.scene_dir / "color" / f"{fid:04d}_color.png"))
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def get_depth(self, idx: int) -> np.ndarray:
        """Return the depth map in meters (float32) for window index idx; DA3 depth is rescaled by da3_scale."""
        import cv2
        fid = self.idx_to_frame_id(idx)
        depth_raw = cv2.imread(
            str(self.depth_dir / f"{fid:04d}_depth.png"),
            cv2.IMREAD_UNCHANGED,
        )
        # Raw PNG values are integers; multiply by the per-scene factor to get meters.
        depth = depth_raw.astype(np.float32) * self.depth_scale_to_meters
        if self.depth_src == "da3":
            depth = depth * self.da3_scale

        return depth

    def get_mask(self, idx: int) -> np.ndarray:
        """Return a boolean mask of pixels labelled with this object's id at window index idx."""
        import cv2
        fid = self.idx_to_frame_id(idx)
        label = cv2.imread(
            str(self.scene_dir / "mask" / f"{fid:04d}_mask.png"),
            cv2.IMREAD_UNCHANGED,
        )
        return label == self.obj_id

    def get_gt_pose(self, idx: int) -> np.ndarray:
        """Return the GT 4x4 object pose (camera frame, meters) for window index idx."""
        fid = self.idx_to_frame_id(idx)
        fmeta = self.load_frame_meta(fid)
        entry = fmeta["objects"][str(self.obj_id)]
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = np.array(entry["R"])
        pose[:3, 3] = np.array(entry["t"])
        return pose

    def get_visib_fract(self, idx: int) -> float:
        """Return the GT visible-fraction of the object at idx (defaults to 1.0 if not stored)."""
        fid = self.idx_to_frame_id(idx)
        fmeta = self.load_frame_meta(fid)
        return fmeta["objects"][str(self.obj_id)].get("visib_fract", 1.0)

    def get_bbox_visib(self, idx: int) -> list:
        """Return the visible-region bounding box stored for the object at idx, or None."""
        fid = self.idx_to_frame_id(idx)
        fmeta = self.load_frame_meta(fid)
        return fmeta["objects"][str(self.obj_id)].get("bbox_visib", None)

    def has_mesh(self) -> bool:
        """True if the scene metadata gives a mesh path for this object."""
        return self.obj_info.get("mesh_path") is not None

    def get_gt_mesh(self):
        """Lazily load and cache the object's GT mesh with trimesh; None if there is no mesh."""
        if not self.has_mesh():
            return None
        if self.init_mesh is None:
            import trimesh
            mesh_path = (self.scene_dir / self.obj_info["mesh_path"]).resolve()
            self.init_mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
        return self.init_mesh

    def get_gt_mesh_diameter(self):
        """Return the object diameter in meters from the metadata, or None."""
        return self.obj_info.get("diameter_m")

    def get_bbox_side_len(self):
        """Return the 3-element bounding-box side lengths (meters) from the metadata, or None."""
        return self.obj_info.get("bbox_side_len")

    def get_object_class(self) -> str:
        """Return the object class name, falling back to 'obj_<id>'."""
        return self.obj_info.get("class_name", f"obj_{self.obj_id}")

    def get_object_symmetries(self) -> dict:
        """Return the symmetry dict {'discrete': [...], 'continuous': [...]} (empty lists if absent)."""
        return self.obj_info.get("symmetries", {"discrete": [], "continuous": []})

    def is_symmetric(self) -> bool:
        """True if the object has any discrete or continuous symmetry."""
        sym = self.get_object_symmetries()
        return bool(sym["discrete"]) or bool(sym["continuous"])

    def get_all_object_ids(self) -> list:
        """Return all object ids (ints) listed in the scene metadata."""
        return [int(k) for k in self.scene_meta["objects"].keys()]

    def __len__(self) -> int:
        """Number of frames in the window."""
        return len(self.frame_ids)
