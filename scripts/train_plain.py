"""A plain PyTorch training script: no Ray imports, no Ray code.

This is what most training scripts look like today. Notebook 05 runs it, unchanged, on a
GPU worker with `ray job submit --entrypoint-num-gpus 1`.

Settings come from environment variables: LR, NUM_EPOCHS, SMOKE_TEST, STORAGE_PATH,
DATA_ROOT, RUN_NAME (see src/settings.py).
"""
import datetime
import os
import socket
import sys
import time

import torch
from torch.nn import CrossEntropyLoss
from torch.optim import Adam

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import build_data_loader  # noqa: E402
from src.model import build_resnet18  # noqa: E402
from src.settings import Settings  # noqa: E402
from src.train_torch import save_checkpoint_and_metrics  # noqa: E402


def main() -> None:
    settings = Settings.from_env()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "none"
    run_name = os.environ.get("RUN_NAME") or datetime.datetime.now(datetime.UTC).strftime("%Y%m%d-%H%M%S")
    # The worker's own disk goes away with the worker, so write to shared storage.
    output_dir = f"{settings.storage_path}/05_plain_scripts/{run_name}"
    print(f"host={socket.gethostname()} gpu={gpu} lr={settings.lr} epochs={settings.num_epochs}")

    model = build_resnet18().to(device)
    optimizer = Adam(model.parameters(), lr=settings.lr)
    criterion = CrossEntropyLoss()
    loader = build_data_loader(settings.data_root, settings.global_batch_size, settings.subset_size)

    for epoch in range(settings.num_epochs):
        start = time.time()
        model.train()
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        print(f"epoch={epoch} loss={loss.item():.4f} seconds={time.time() - start:.0f}")
        save_checkpoint_and_metrics(model, {"epoch": epoch, "loss": loss.item()}, output_dir)
    print(f"checkpoint: {output_dir}/model.pt")


if __name__ == "__main__":
    main()
