"""Entraînement par cellule et évaluation par image."""

from collections import Counter

import torch
from torch.nn import functional as F
from tqdm import tqdm

from ..models import make_grid
from .metrics import metrics_at_train_step, predict_with_majority


class NCATrainer:
    """Entraîne la règle locale et évalue ses prédictions par image."""

    def __init__(self, model, device, learning_rate=1e-3, train_steps=8,
                 max_steps=30, threshold=0.9, callbacks=(), min_steps=None):
        if min_steps is None:
            min_steps = train_steps
        if not 1 <= train_steps <= min_steps <= max_steps:
            raise ValueError("Il faut des entiers tels que 1 <= train_steps <= min_steps <= max_steps")
        if not 0.5 <= threshold < 1:
            raise ValueError("threshold doit être compris entre 0.5 inclus et 1 exclu")
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.train_steps = train_steps
        self.min_steps = min_steps
        self.max_steps = max_steps
        self.threshold = threshold
        self.callbacks = list(callbacks)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.history = []
        self.epoch = 0

    def train_epoch(self, loader):
        self.model.train()
        loss_sum = 0.0
        active_count = 0
        desc = f"Époque {self.epoch} · entraînement"
        for images, labels in tqdm(loader, desc=desc, unit="lot", leave=False):
            grid = make_grid(images, self.model.num_channels, self.device)
            labels = labels.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            final_grid = self.model(grid, steps=self.train_steps)
            active = final_grid[..., self.model.ACTIVE] > 0.5
            logits = final_grid[..., self.model.SCORES]
            targets = labels[:, None, None].expand_as(active)
            count = active.sum().item()
            if count == 0:
                continue
            loss = F.cross_entropy(logits[active], targets[active])
            loss.backward()
            self.optimizer.step()
            loss_sum += loss.item() * count
            active_count += count
        return loss_sum / active_count if active_count else float("nan")

    def train(self, train_loader, val_loader, epochs=1):
        """Entraîne sur plusieurs époques et valide après chacune."""
        if epochs < 1:
            raise ValueError("epochs doit être un entier positif")
        for _ in range(epochs):
            self.epoch += 1
            train_loss = self.train_epoch(train_loader)
            validation = self.val(val_loader)
            metrics = {"epoch": self.epoch, "train_loss": train_loss, **validation}
            self.history.append(metrics)
            tqdm.write(
                f"Époque {self.epoch} | perte {train_loss:.4f} | "
                f"précision {metrics['val_accuracy']:.2%} | consensus {metrics['val_consensus_rate']:.2%}"
            )
            for callback in self.callbacks:
                callback.on_epoch_end(self, self.epoch, metrics)
        return self.history

    def predict(self, grid, on_step=None):
        return predict_with_majority(
            self.model, grid, self.threshold, self.max_steps,
            min_steps=self.min_steps, on_step=on_step,
        )

    @torch.no_grad()
    def evaluate(self, loader, prefix):
        self.model.eval()
        correct = decided = total = 0
        fixed_totals = Counter()

        phase = "Validation" if prefix == "val" else "Test"
        for images, labels in tqdm(loader, desc=phase, unit="lot", leave=False):
            labels = labels.to(self.device, non_blocking=True)
            grid = make_grid(images, self.model.num_channels, self.device)

            def capture_train_step(step, current_grid):
                if step == self.train_steps:
                    fixed_totals.update(metrics_at_train_step(self.model, current_grid, labels))

            predictions, _ = self.predict(grid, on_step=capture_train_step)
            correct += (predictions == labels).sum().item()
            decided += (predictions >= 0).sum().item()
            total += labels.numel()
        if total == 0:
            raise ValueError("Le jeu d’évaluation est vide")
        # Si aucune image n’a voté, les moyennes sur ces images sont indéfinies.
        valid_total = fixed_totals["valid_images"]
        valid_denominator = valid_total or float("nan")
        return {
            f"{prefix}_accuracy": correct / total,
            f"{prefix}_consensus_rate": decided / total,
            f"{prefix}_vote_accuracy_at_train_steps": fixed_totals["vote_correct"] / total,
            f"{prefix}_active_image_rate_at_train_steps": valid_total / total,
            f"{prefix}_mean_score_accuracy_at_train_steps": fixed_totals["mean_correct"] / valid_denominator,
            f"{prefix}_local_correct_fraction_at_train_steps": fixed_totals["local_fraction_sum"] / valid_denominator,
        }

    def val(self, val_loader):
        """Mesure les performances sur le jeu de validation."""
        return self.evaluate(val_loader, "val")

    def test(self, test_loader):
        """Mesure les performances finales sur le jeu de test séparé."""
        metrics = self.evaluate(test_loader, "test")
        print(f"Test accuracy={metrics['test_accuracy']:.2%} | "
              f"consensus={metrics['test_consensus_rate']:.2%}")
        return metrics
