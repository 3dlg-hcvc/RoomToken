"""Exercise stored height metadata, fixed architecture, and SceneState geometry."""

import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np
import torch

from data_processing.dataset import DEFAULT_SLICE_HEIGHTS_M, dataset_geometry
from data_processing.preprocess import preprocess
from data_processing.visualization import preview_processed_scene
from mdirt.data_modules.multi_slice import RoomTokensDataModule
from mdirt.evaluation import colliding_objects, evaluate
from mdirt.export import export_scenes
from mdirt.inference import recover_attributes
from mdirt.models.training import rotate_rooms
from mdirt.utils.conditioning import load_conditions

FIXTURES = Path(__file__).parent / "fixtures"


class RoomTokensTest(unittest.TestCase):
    def test_box_collisions_exclude_touching_objects(self):
        def box(x, z=0):
            return {"position": [x, 0, z], "size": [1, 1, 1], "orientation": [0, 0, 0]}

        self.assertEqual(colliding_objects([box(0), box(1), box(0, 1)]), 0)
        self.assertEqual(colliding_objects([box(0), box(0.5), box(1)]), 3)

    def test_room_rotation_preserves_alignment_and_adjusts_yaw(self):
        fields = ("image_semantic", "image_color", "image_part", "inst_map", "fixed_mask")
        room = torch.arange(9).reshape(1, 3, 3, 1)
        batch = {key: room.clone() for key in fields}
        batch["height_lut"] = torch.tensor([[1.0, 2.0, 0.0]])
        batch["offset_lut"] = torch.tensor([[0.0, 0.5, 0.0]])
        turns = random.Random("19001:3:1:2").randrange(4)
        batch["orient_lut"] = torch.tensor([[turns * math.pi / 2, 0.4, 0.0]])
        state = torch.get_rng_state()
        rotated = rotate_rooms(batch, 19001, 3, 1, 2)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        for key in fields:
            torch.testing.assert_close(rotated[key], torch.rot90(room, turns, dims=(1, 2)))
        self.assertAlmostEqual(rotated["orient_lut"][0, 0].item(), 2 * math.pi, places=5)
        self.assertAlmostEqual(
            rotated["orient_lut"][0, 1].item(),
            (0.4 - turns * math.pi / 2) % (2 * math.pi),
            places=5,
        )
        self.assertEqual(rotated["orient_lut"][0, 2].item(), 0.0)
        for key in ("height_lut", "offset_lut"):
            torch.testing.assert_close(rotated[key], batch[key])

    def test_geometry_heads_receive_generated_factors_and_fixed_architecture(self):
        arch = torch.tensor([[[[2], [0]]]])
        fixed = arch == 2
        semantic = torch.tensor([[[[2], [0]]]])
        payload = {
            "semantic": semantic,
            "color": torch.full_like(semantic, 3),
            "part": torch.full_like(semantic, 2),
        }
        instances = torch.full_like(semantic, -1)
        labels = torch.tensor([6])
        model = SimpleNamespace(
            predict_geometry=Mock(return_value={"orientations": {}, "heights": {}, "offsets": {}})
        )
        recover_attributes(model, payload, instances, arch, fixed, labels)
        model.predict_geometry.assert_called_once_with(payload, instances, arch, fixed, labels)

    def test_preprocessing_preserves_geometry_and_split(self):
        for heights in (DEFAULT_SLICE_HEIGHTS_M, [0.1, 1.1]):
            with self.subTest(heights=heights), tempfile.TemporaryDirectory() as directory:
                dataset_path = Path(directory) / "rooms.h5"
                geometry = {"grid_size": 32, "resolution_m": 0.2, "slice_heights_m": list(heights)}
                preprocess(FIXTURES / "splits.csv", dataset_path, geometry)
                self.assertEqual(dataset_geometry(dataset_path), geometry)
                preview = Path(directory) / "preview.png"
                self.assertEqual(preview_processed_scene(dataset_path, preview, "val", 0), "validation-room")
                self.assertTrue(preview.is_file())
                with self.assertRaises(ValueError):
                    preview_processed_scene(dataset_path, preview, "val", 1)
                with h5py.File(dataset_path) as dataset:
                    slices = dataset["slices/test-room"][:]
                    count = len(heights)
                    self.assertEqual(slices.shape, (3 * count, 32, 32))
                    self.assertTrue(np.isin(slices[count : 2 * count], [0, 1]).all())
                    self.assertGreater(slices[:count].max(), 4)
                condition = load_conditions(dataset_path, "test", 0, 1, geometry)[0]
                self.assertEqual(condition["scene_id"], "test-room")
                self.assertEqual(condition["label"], 6)
                self.assertTrue(condition["fixed"].any())
                self.assertFalse((condition["architecture"] > 4).any())
                self.assertTrue(condition["floor"].any())
                datamodule = RoomTokensDataModule(dataset_path, geometry, 3, 1, 0, 1, False, 1, 1.0)
                datamodule.setup("fit")
                batch = next(iter(datamodule.train_dataloader()))
                furniture = batch["image_semantic"] >= 5
                self.assertTrue(furniture.any())
                self.assertTrue((batch["image_color"][furniture] < 3).all())

    def test_export_uses_saved_prediction_and_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            geometry = {"grid_size": 8, "resolution_m": 0.25, "slice_heights_m": [0.1, 1.1]}
            semantic = torch.zeros(8, 8, 2, dtype=torch.long)
            semantic[2:4, 2:4] = 22
            instances = torch.where(semantic > 0, 1, -1)
            floor = torch.zeros(8, 8, dtype=torch.bool)
            floor[1:7, 1:7] = True
            sample = {
                "semantic": semantic,
                "instances": instances,
                "architecture": torch.zeros_like(semantic),
                "floor": floor,
                "orientations": {1: 0.25},
                "heights": {1: 1.25},
                "offsets": {1: 0.5},
                "scene_id": "test-room",
            }
            artifact = root / "samples.pt"
            torch.save({"geometry": geometry, "samples": [sample]}, artifact)
            export_scenes(
                SimpleNamespace(
                    samples=artifact,
                    output_dir=root,
                    asset_catalog=None,
                    retrieval_mode="3d",
                    geometry_source="learned",
                )
            )
            output = json.loads((root / "sample_0000_scenestate.json").read_text())
            furniture = output["scene"]["object"]
            self.assertEqual(len(furniture), 1)
            self.assertEqual(furniture[0]["class_label"], "chair")
            self.assertEqual(furniture[0]["bbox"]["position"][2], 1.125)
            self.assertEqual(furniture[0]["bbox"]["size"], [0.5, 1.25, 0.5])
            floor_element = output["scene"]["arch"]["elements"][0]
            self.assertEqual(floor_element["depth"], 0.05)
            self.assertEqual(floor_element["materials"][0]["diffuse"], "#929898")
            self.assertEqual(output["skippedInstances"], [])
            metrics = evaluate(root)
            self.assertEqual(metrics["objects"], 1)
            self.assertEqual(metrics["bbox_collision_rate"], 0)
            self.assertGreater(metrics["bbox_navigability"], 0)
            export_scenes(
                SimpleNamespace(
                    samples=artifact,
                    output_dir=root,
                    asset_catalog=None,
                    retrieval_mode="3d",
                    geometry_source="slices",
                )
            )
            output = json.loads((root / "sample_0000_scenestate.json").read_text())
            box = output["scene"]["object"][0]["bbox"]
            self.assertAlmostEqual(box["size"][1], 1.0)
            self.assertAlmostEqual(box["position"][2], 0.45)
