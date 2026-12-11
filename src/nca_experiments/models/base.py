"""Règle locale appliquée à une grille ou à un lot de grilles."""

from abc import ABC, abstractmethod

import torch
from torch import nn
from torch.nn import functional as F


class BaseCell(nn.Module, ABC):
    """Applique la même règle locale à toutes les cellules d’une grille."""

    def __init__(self, grid, neighborhood_size=3, num_channels=16):
        super().__init__()
        if neighborhood_size < 1 or neighborhood_size % 2 == 0:
            raise ValueError("neighborhood_size doit être un entier impair positif")

        grid = torch.as_tensor(grid, dtype=torch.float32)
        if grid.ndim not in (3, 4) or 0 in grid.shape or grid.shape[-1] != num_channels:
            raise ValueError("grid doit avoir la forme (H, W, C) ou (B, H, W, C)")
        self.register_buffer("grid", grid.clone(), persistent=False)
        self.num_channels = num_channels
        self.neighborhood_size = neighborhood_size

    def kernel(self, grid):
        """Renvoie un vecteur par cellule, avec des zéros hors de la grille."""
        channels_first = grid.permute(0, 3, 1, 2)
        patches = F.unfold(
            channels_first,
            kernel_size=self.neighborhood_size,
            padding=self.neighborhood_size // 2,
        )
        return patches.transpose(1, 2)  # (lot, cellules, valeurs du voisinage)

    @abstractmethod
    def update(self, cell, kernel):
        """Calcule le nouvel état de chaque cellule à partir de son voisinage."""
        raise NotImplementedError

    def forward(self, grid=None, steps=1):
        if steps < 1:
            raise ValueError("steps doit être un entier positif")
        grid = self.grid if grid is None else grid
        if grid.ndim not in (3, 4):
            raise ValueError("grid doit être un tenseur de forme (H, W, C) ou (B, H, W, C)")
        if grid.shape[-1] != self.num_channels:
            raise ValueError("Nombre de canaux inattendu")

        single_image = grid.ndim == 3
        if single_image:
            grid = grid.unsqueeze(0)
        for _ in range(steps):
            cells = grid.flatten(1, 2)  # (lot, hauteur × largeur, canaux)
            next_cells = self.update(cells, self.kernel(grid))
            if next_cells.shape != cells.shape:
                raise ValueError("update doit renvoyer tous les canaux de chaque cellule")
            grid = next_cells.reshape_as(grid)
        return grid.squeeze(0) if single_image else grid

    def step(self):
        """Avance la grille stockée d’un pas."""
        self.grid = self.forward(self.grid)
        return self.grid

    def show(self, cmap="gray"):
        import matplotlib.pyplot as plt

        grid = self.grid.detach().cpu()
        if grid.ndim == 4:
            grid = grid[0]
        if cmap == "rgb" and self.num_channels >= 3:
            plt.imshow(grid[..., :3].numpy())
        else:
            plt.imshow(grid[..., 0].numpy(), cmap="gray", vmin=0, vmax=1)
        plt.show()
