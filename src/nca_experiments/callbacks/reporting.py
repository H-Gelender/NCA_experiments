"""Historique des époques et sauvegarde des meilleurs poids."""

import csv
from pathlib import Path

import torch


class CSVHistory:
    def __init__(self, path):
        self.path = Path(path)

    def on_epoch_end(self, trainer, epoch, metrics):
        with self.path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=metrics)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(metrics)


class BestCheckpoint:
    """Conserve la première époque qui atteint la meilleure précision en validation."""

    def __init__(self, path, architecture, config):
        self.path = Path(path)
        self.architecture = architecture
        self.config = config
        self.best_accuracy = -1.0

    def on_epoch_end(self, trainer, epoch, metrics):
        accuracy = metrics["val_accuracy"]
        if accuracy <= self.best_accuracy:
            return
        checkpoint = {
            "epoch": epoch,
            "val_accuracy": accuracy,
            "model_state_dict": trainer.model.state_dict(),
            "architecture": self.architecture,
            "config": self.config,
        }
        temporary = self.path.with_suffix(".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(self.path)
        self.best_accuracy = accuracy
