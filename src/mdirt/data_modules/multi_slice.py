"""Load RoomTokens, assign instance colors, and batch labeled rooms."""

from functools import partial

import h5py
import lightning as L
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from mdirt.utils.factorized_tokens import halfsplit_to_factorized

STRUCTURAL_CLASS_IDS = (1, 2, 3)


def _set_worker_num_threads(num_threads, worker_id):
    if num_threads > 0:
        torch.set_num_threads(num_threads)


def _exterior_mask_2d(sem_2d: np.ndarray) -> np.ndarray:
    """Find empty cells connected to the grid border."""
    H, W = sem_2d.shape
    passable = sem_2d == 0

    exterior = np.zeros((H, W), dtype=bool)
    exterior[0, :] = passable[0, :]
    exterior[-1, :] = passable[-1, :]
    exterior[:, 0] = passable[:, 0]
    exterior[:, -1] = passable[:, -1]

    while True:
        expanded = exterior.copy()
        expanded[1:, :] |= exterior[:-1, :]
        expanded[:-1, :] |= exterior[1:, :]
        expanded[:, 1:] |= exterior[:, :-1]
        expanded[:, :-1] |= exterior[:, 1:]
        expanded &= passable
        if np.array_equal(expanded, exterior):
            break
        exterior = expanded

    return exterior


def compute_fixed_mask(semantic: np.ndarray) -> np.ndarray:
    """Fix architecture and exterior cells."""
    mask = np.zeros_like(semantic, dtype=np.uint8)

    for cid in STRUCTURAL_CLASS_IDS:
        mask[semantic == cid] = 1

    original_shape = semantic.shape
    flat = semantic.reshape(-1, *original_shape[-2:])
    mask_flat = mask.reshape(-1, *original_shape[-2:])

    for i in range(flat.shape[0]):
        exterior = _exterior_mask_2d(flat[i])
        mask_flat[i][exterior] = 1

    return mask.reshape(original_shape)


class RoomDataset(Dataset):
    """Read raster channels and instance attributes in split order."""

    def __init__(self, dataset, split, geometry):
        self.labels = dataset[f"{split}/room_types"][:]
        indices = dataset[f"{split}/indices"][:]
        if len(indices) != len(self.labels):
            raise ValueError(f"Mismatched indices and room labels in {split}")
        ids = dataset["scene_ids"].asstr()[:]
        size = geometry["grid_size"]
        self.count = len(geometry["slice_heights_m"])
        expected = (3 * self.count, size, size)
        self.rooms = []
        for index in indices:
            scene_id = ids[index]
            channels = dataset["slices"][scene_id][:]
            if channels.shape != expected:
                raise ValueError(f"Unexpected slice dimensions for {scene_id}")
            attrs = [dataset[f"{name}/{scene_id}"][1:] for name in ("orientations", "heights", "offsets")]
            self.rooms.append((channels, attrs))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        channels, attrs = self.rooms[index]
        packed = channels[: self.count]
        tensors = [
            torch.from_numpy(packed.astype(np.int64)),
            torch.from_numpy(compute_fixed_mask(packed)),
            torch.from_numpy(channels[2 * self.count :].astype(np.int64) - 1),
        ]
        orientations, heights, offsets = (
            np.nan_to_num(attr.astype(np.float32), posinf=0.0, neginf=0.0) for attr in attrs
        )
        orientations *= (2.0 * np.pi) / 65535.0
        return (
            *tensors,
            int(self.labels[index]),
            torch.from_numpy(orientations),
            torch.from_numpy(heights),
            torch.from_numpy(offsets),
        )


class RoomTokensDataModule(L.LightningDataModule):
    """Batch rooms and balance training draws by room type."""

    def __init__(
        self,
        path,
        geometry,
        num_colors,
        batch_size,
        num_workers,
        prefetch_factor,
        persistent_workers,
        worker_num_threads,
        sampler_alpha,
    ):
        super().__init__()
        self.path = path
        self.geometry = geometry
        self.num_colors = num_colors
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.persistent_workers = persistent_workers
        self.worker_num_threads = worker_num_threads
        self.sampler_alpha = sampler_alpha

    def setup(self, stage=None):
        with h5py.File(self.path, "r") as dataset:
            self.training = RoomDataset(dataset, "train", self.geometry)
            self.validation = RoomDataset(dataset, "val", self.geometry)

    def _collate(self, rows):
        packed, boundary, instances, labels, orientation, height, offset = zip(*rows)
        packed, fixed, instances = [
            torch.stack(values).permute(0, 2, 3, 1) for values in (packed, boundary, instances)
        ]
        semantic, _, part = halfsplit_to_factorized(packed)
        color = self._graph_recolor_instances(semantic, instances, self.num_colors)
        return {
            "image_semantic": semantic,
            "image_color": color,
            "image_part": part,
            "fixed_mask": fixed,
            "inst_map": instances,
            "label": torch.as_tensor(labels),
            "orient_lut": pad_sequence(orientation, batch_first=True),
            "height_lut": pad_sequence(height, batch_first=True),
            "offset_lut": pad_sequence(offset, batch_first=True),
        }

    def _loader(self, dataset, sampler=None):
        workers = self.num_workers
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            collate_fn=self._collate,
            num_workers=workers,
            prefetch_factor=self.prefetch_factor if workers else None,
            persistent_workers=bool(workers and self.persistent_workers),
            worker_init_fn=partial(_set_worker_num_threads, self.worker_num_threads) if workers else None,
        )

    def train_dataloader(self):
        labels = self.training.labels
        types, counts = np.unique(labels, return_counts=True)
        frequencies = dict(zip(types, counts))
        weights = np.asarray(
            [(1.0 / frequencies[label]) ** self.sampler_alpha for label in labels], dtype=np.float64
        )
        sampler = WeightedRandomSampler(weights, num_samples=len(labels), replacement=True)
        return self._loader(self.training, sampler)

    def val_dataloader(self):
        return self._loader(self.validation)

    @staticmethod
    def _dilate_footprint(mask: torch.Tensor, radius: int) -> torch.Tensor:
        if radius <= 0:
            return mask
        x = mask.to(dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        k = 2 * int(radius) + 1
        x = torch.nn.functional.max_pool2d(x, kernel_size=k, stride=1, padding=int(radius))
        return x[0, 0] > 0

    def _graph_recolor_instances(
        self,
        semantic: torch.Tensor,
        inst_map: torch.Tensor,
        num_colors: int,
    ) -> torch.Tensor:
        """Assign distinct colors to nearby instances of the same class."""
        color = torch.full_like(semantic, num_colors, dtype=torch.long)
        radius = 2

        for b in range(semantic.shape[0]):
            sem_b = semantic[b]
            inst_b = inst_map[b]
            for semantic_id in torch.unique(sem_b):
                if semantic_id < 5:
                    continue
                group_mask = sem_b == semantic_id
                inst_ids = torch.unique(inst_b[group_mask & (inst_b >= 0)])
                inst_ids = [int(v.item()) for v in inst_ids]
                if not inst_ids:
                    continue

                footprints = {}
                areas = {}
                paint_masks = {}
                for iid in inst_ids:
                    mask3 = (inst_b == iid) & group_mask
                    fp = mask3.any(dim=-1)
                    footprints[iid] = fp
                    areas[iid] = int(fp.sum().item())
                    paint_masks[iid] = mask3

                neighbors = {iid: set() for iid in inst_ids}
                dilated = {iid: self._dilate_footprint(fp, radius) for iid, fp in footprints.items()}
                for i, a in enumerate(inst_ids):
                    for b_i in inst_ids[i + 1 :]:
                        if bool((dilated[a] & footprints[b_i]).any()) or bool(
                            (dilated[b_i] & footprints[a]).any()
                        ):
                            neighbors[a].add(b_i)
                            neighbors[b_i].add(a)

                assignment = _assign_colors(neighbors, areas, num_colors)
                for iid in inst_ids:
                    chosen = assignment[iid]
                    color[b] = torch.where(
                        paint_masks[iid],
                        torch.full_like(color[b], chosen),
                        color[b],
                    )
        return color


def _assign_colors(neighbors, areas, num_colors):
    """Color each connected group of nearby objects."""
    assignment: dict[int, int] = {}

    def assign_greedy(nodes: list[int]) -> None:
        for iid in sorted(nodes, key=lambda x: (-len(neighbors[x]), -areas[x], x)):
            used = {assignment[n] for n in neighbors[iid] if n in assignment}
            available = [c for c in range(num_colors) if c not in used]
            if available:
                counts = {c: sum(1 for v in assignment.values() if v == c) for c in available}
                chosen = min(available, key=lambda c: (counts[c], c))
            else:
                scores = []
                for c in range(num_colors):
                    score = sum(1 for n in neighbors[iid] if assignment.get(n) == c)
                    scores.append((score, c))
                chosen = min(scores)[1]
            assignment[iid] = chosen

    def color_component(nodes: list[int]) -> bool:
        node_set = set(nodes)
        component_assignment: dict[int, int] = {}
        max_calls = max(1000, len(nodes) * 256)
        calls = 0

        def pick_node() -> int:
            uncolored = [iid for iid in nodes if iid not in component_assignment]
            return max(
                uncolored,
                key=lambda iid: (
                    len({component_assignment[n] for n in neighbors[iid] if n in component_assignment}),
                    len(neighbors[iid] & node_set),
                    areas[iid],
                ),
            )

        def search() -> bool:
            nonlocal calls
            calls += 1
            if calls > max_calls:
                return False
            if len(component_assignment) == len(nodes):
                return True

            iid = pick_node()
            used = {component_assignment[n] for n in neighbors[iid] if n in component_assignment}
            candidates = [c for c in range(num_colors) if c not in used]
            color_counts = {c: sum(1 for v in component_assignment.values() if v == c) for c in candidates}
            for chosen in sorted(candidates, key=lambda c: (color_counts[c], c)):
                component_assignment[iid] = chosen
                if search():
                    return True
                del component_assignment[iid]
            return False

        if search():
            assignment.update(component_assignment)
            return True
        return False

    seen = set()
    for root in sorted(neighbors, key=lambda x: (-len(neighbors[x]), -areas[x], x)):
        if root in seen:
            continue
        stack = [root]
        component = []
        seen.add(root)
        while stack:
            iid = stack.pop()
            component.append(iid)
            for n in neighbors[iid]:
                if n not in seen:
                    seen.add(n)
                    stack.append(n)
        if not color_component(component):
            assign_greedy(component)
    return assignment
