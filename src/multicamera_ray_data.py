"""Multi-camera + lidar training fed by Ray Data, trained with Ray Train v2.

The shape of a perception training run: one row per timestamp holding every camera's
JPEG and the lidar sweep. Ray Data streams the rows from storage, decodes and augments
them on CPU workers, and hands batches to Ray Train workers on GPUs. Nothing is copied
to local disk first, and the GPUs don't wait on decoding.

    python src/multicamera_ray_data.py                      # make the toy dataset, then train
    NUM_WORKERS=4 python src/multicamera_ray_data.py        # same code, four GPUs
    RUN_NAME=mc-1 python src/multicamera_ray_data.py        # same name + storage path = resume

The dataset is synthetic (tinted noise per class), so the example runs anywhere and the
loss visibly drops. Point DATA_PATH at your own Parquet of JPEG bytes to use real frames.

Docs:
  https://docs.ray.io/en/latest/train/user-guides/data-loading-preprocessing.html
  https://docs.ray.io/en/latest/train/user-guides/fault-tolerance.html
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
import time

import numpy as np
import torch
from torch import nn

import ray
import ray.train
import ray.train.torch
from ray.train import Checkpoint, CheckpointConfig, FailureConfig, RunConfig, ScalingConfig
from ray.train.torch import TorchTrainer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.settings import ray_init_with_repo, resolve_storage_path  # noqa: E402

CAMERAS = ["front", "front_left", "front_right", "rear_left", "rear_right"]
NUM_CLASSES = 4
NUM_POINTS = 4096          # lidar points per sweep: x, y, z, intensity

NUM_ROWS = int(os.environ.get("NUM_ROWS", "4000"))
IMG_H = int(os.environ.get("IMG_H", "360"))
IMG_W = int(os.environ.get("IMG_W", "640"))
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "2"))
NUM_EPOCHS = int(os.environ.get("NUM_EPOCHS", "3"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))     # per worker
RUN_NAME = os.environ.get("RUN_NAME", f"multicam-{int(time.time())}")
STORAGE_PATH = resolve_storage_path(os.environ.get("STORAGE_PATH", "artifact://pytorch-to-ray-train/multicam"))
DATA_PATH = os.environ.get("DATA_PATH", f"{STORAGE_PATH}/toy-dataset")


# 1. A toy dataset with the same shape as drive logs: one row per timestamp.
def make_rows(batch: dict) -> dict:
    from PIL import Image

    rng = np.random.default_rng(int(batch["id"][0]))
    out = {"timestamp": batch["id"].astype(np.int64), "label": batch["id"] % NUM_CLASSES}
    tints = np.array([[200, 60, 60], [60, 200, 60], [60, 60, 200], [200, 200, 60]], dtype=np.int16)
    for cam in CAMERAS:
        jpgs = []
        for label in out["label"]:
            noise = rng.integers(0, 120, size=(IMG_H, IMG_W, 3), dtype=np.int16)
            img = np.clip(noise + tints[label] // 2, 0, 255).astype(np.uint8)
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=85)
            jpgs.append(buf.getvalue())
        out[f"cam_{cam}"] = np.array(jpgs, dtype=object)
    sweeps = rng.normal(size=(len(out["label"]), NUM_POINTS, 4)).astype(np.float32)
    sweeps[..., 3] += out["label"][:, None]          # the class leaks into intensity too
    out["lidar"] = np.array([s.tobytes() for s in sweeps], dtype=object)
    return out


def write_toy_dataset() -> None:
    print(f"Writing {NUM_ROWS} rows of {len(CAMERAS)} cameras + lidar to {DATA_PATH}")
    ray.data.range(NUM_ROWS, override_num_blocks=max(NUM_ROWS // 100, 1)).map_batches(
        make_rows, batch_size=100
    ).write_parquet(DATA_PATH)


# 2. Decode and augment on CPU workers. Runs in parallel with training.
def decode(batch: dict) -> dict:
    from PIL import Image

    images = np.stack(
        [
            np.stack([np.asarray(Image.open(io.BytesIO(b))) for b in batch[f"cam_{cam}"]])
            for cam in CAMERAS
        ],
        axis=1,
    )                                                  # [B, cams, H, W, 3]
    if np.random.rand() < 0.5:
        images = images[:, :, :, ::-1]                 # horizontal flip
    images = np.ascontiguousarray(images.transpose(0, 1, 4, 2, 3))   # [B, cams, 3, H, W]
    points = np.stack([np.frombuffer(b, dtype=np.float32).reshape(NUM_POINTS, 4) for b in batch["lidar"]])
    return {"images": images, "points": points, "label": batch["label"].astype(np.int64)}


# 3. A small camera + lidar model. Swap in your own.
class MultiCamLidarNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cam = nn.Sequential(                       # shared across cameras
            nn.Conv2d(3, 16, 5, stride=4), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.lidar = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 32))   # PointNet-lite
        self.head = nn.Linear(32 * len(CAMERAS) + 32, NUM_CLASSES)

    def forward(self, images: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        b, c = images.shape[:2]
        cam_feats = self.cam(images.flatten(0, 1)).view(b, -1)
        lidar_feats = self.lidar(points).max(dim=1).values
        return self.head(torch.cat([cam_feats, lidar_feats], dim=1))


# 4. The training loop. Three Ray Train lines: prepare_model, get_dataset_shard, report.
def train_loop(config: dict) -> None:
    device = ray.train.torch.get_device()
    model = ray.train.torch.prepare_model(MultiCamLidarNet())
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    start_epoch = 0
    checkpoint = ray.train.get_checkpoint()
    if checkpoint:                                     # resume after a failure or a retry
        with checkpoint.as_directory() as d:
            state = torch.load(os.path.join(d, "state.pt"), map_location="cpu")
        target = model.module if hasattr(model, "module") else model
        target.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start_epoch = state["epoch"] + 1

    shard = ray.train.get_dataset_shard("train")
    for epoch in range(start_epoch, config["epochs"]):
        seen, total_loss, steps, t0 = 0, 0.0, 0, time.time()
        for batch in shard.iter_torch_batches(batch_size=config["batch_size"], prefetch_batches=4):
            images = batch["images"].to(device, non_blocking=True).float() / 255.0
            points = batch["points"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            loss = loss_fn(model(images, points), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            seen += labels.shape[0]
            total_loss += loss.item()
            steps += 1
        metrics = {
            "epoch": epoch,
            "loss": total_loss / max(steps, 1),
            "timestamps_per_s_per_worker": seen / (time.time() - t0),
        }
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = None
            if ray.train.get_context().get_world_rank() == 0:
                target = model.module if hasattr(model, "module") else model
                torch.save({"model": target.state_dict(), "opt": opt.state_dict(), "epoch": epoch},
                           os.path.join(tmp, "state.pt"))
                ckpt = Checkpoint.from_directory(tmp)
            ray.train.report(metrics, checkpoint=ckpt)
        if ray.train.get_context().get_world_rank() == 0:
            print(metrics)


def main() -> None:
    ray_init_with_repo()
    if not os.environ.get("DATA_PATH"):
        write_toy_dataset()

    ds = ray.data.read_parquet(DATA_PATH).map_batches(decode, batch_size=32, num_cpus=1)

    trainer = TorchTrainer(
        train_loop,
        train_loop_config={"epochs": NUM_EPOCHS, "batch_size": BATCH_SIZE},
        scaling_config=ScalingConfig(num_workers=NUM_WORKERS, use_gpu=True),
        run_config=RunConfig(
            name=RUN_NAME,
            storage_path=STORAGE_PATH,
            checkpoint_config=CheckpointConfig(num_to_keep=2),
            failure_config=FailureConfig(max_failures=2),
        ),
        datasets={"train": ds},
    )
    result = trainer.fit()
    print("Final metrics:", result.metrics)
    print("Checkpoint:", result.checkpoint)


if __name__ == "__main__":
    main()
