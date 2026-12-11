"""Automate cellulaire de classification MNIST."""

import torch
from torch import nn

from .base import BaseCell


class MNISTNCA(BaseCell):
    """Apprend les variations de scores et de mémoire à partir du voisinage."""

    PIXEL = 0
    SCORES = slice(1, 11)
    ACTIVE = 11
    STATE_AGE = 12
    MEMORY = slice(13, None)
    MIN_CHANNELS = 13

    def __init__(self, grid, neighborhood_size=3, num_channels=16, hidden_size=64):
        if num_channels < self.MIN_CHANNELS:
            raise ValueError("Il faut au moins 13 canaux : pixel, scores, état et durée")
        super().__init__(grid, neighborhood_size, num_channels)
        self.rule = nn.Sequential(
            nn.Linear(num_channels * neighborhood_size ** 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_channels - 3),
        )

    def kernel(self, grid):
        active = grid[..., self.ACTIVE] > 0.5
        visible = grid.clone()
        visible[..., :self.ACTIVE] = grid[..., :self.ACTIVE] * active.unsqueeze(-1)
        visible[..., self.MEMORY] = grid[..., self.MEMORY] * active.unsqueeze(-1)
        return super().kernel(visible)

    def set_activity(self, grid, active):
        """Renvoie une grille dont l’âge repart de zéro pour les cellules qui changent d’état."""
        active = torch.as_tensor(active, dtype=torch.bool, device=grid.device)
        if active.shape != grid.shape[:-1]:
            raise ValueError("Le masque doit avoir une valeur par cellule")

        was_active = grid[..., self.ACTIVE] > 0.5
        result = grid.clone()
        result[..., self.ACTIVE] = active
        result[..., self.STATE_AGE] = torch.where(active == was_active, grid[..., self.STATE_AGE], 0)
        result[..., self.SCORES] = grid[..., self.SCORES] * active.unsqueeze(-1)
        result[..., self.MEMORY] = grid[..., self.MEMORY] * active.unsqueeze(-1)
        return result

    def update(self, cell, kernel):
        delta = self.rule(kernel)
        active = (cell[..., self.ACTIVE] > 0.5).unsqueeze(-1)
        next_cell = cell.clone()
        next_cell[..., self.SCORES] = (cell[..., self.SCORES] + delta[..., :10]) * active
        next_cell[..., self.MEMORY] = (cell[..., self.MEMORY] + delta[..., 10:]) * active
        next_cell[..., self.STATE_AGE] = cell[..., self.STATE_AGE] + 1
        return next_cell

    def votes(self, grid=None):
        """Renvoie -1 pour les cellules mortes, sinon un chiffre de 0 à 9."""
        grid = self.grid if grid is None else grid
        digits = grid[..., self.SCORES].argmax(dim=-1)
        return torch.where(grid[..., self.ACTIVE] > 0.5, digits, -1)

    def show(self, cmap="gray"):
        """Affiche en noir les cellules mortes."""
        import matplotlib.pyplot as plt

        grid = self.grid.detach().cpu()
        if grid.ndim == 4:
            grid = grid[0]
        visible_pixel = grid[..., self.PIXEL] * (grid[..., self.ACTIVE] > 0.5)
        plt.imshow(visible_pixel.numpy(), cmap="gray", vmin=0, vmax=1)
        plt.show()

    def majority(self, grid=None, threshold=0.5):
        """Renvoie le chiffre qui dépasse le seuil, ou None en l’absence de majorité."""
        if not 0.5 <= threshold < 1:
            raise ValueError("threshold doit être compris entre 0.5 inclus et 1 exclu")
        votes = self.votes(grid)
        if votes.ndim != 2:
            raise ValueError("majority attend une seule image")
        valid = votes[votes >= 0]
        if valid.numel() == 0:
            return None
        counts = torch.bincount(valid, minlength=10)
        winner = counts.argmax()
        if counts[winner].item() > valid.numel() * threshold:
            return int(winner.item())
        return None


def make_grid(images, num_channels, device):
    """Transforme un lot d’images (B, 1, H, W) en grilles (B, H, W, C)."""
    images = images.to(device, non_blocking=True)
    batch, _, height, width = images.shape
    grid = images.new_zeros((batch, height, width, num_channels))
    grid[..., MNISTNCA.PIXEL] = images[:, 0]
    grid[..., MNISTNCA.ACTIVE] = 1
    return grid
