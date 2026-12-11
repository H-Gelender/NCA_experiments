"""Animation des votes pour une image de validation."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from ..models import make_grid


class VoteGifCallback:
    """Enregistre les votes successifs d’une image de validation à chaque époque."""
    # Une couleur fixe par chiffre, dans l'ordre 0 à 9.
    COLORS = np.array([
        [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200],
        [245, 130, 48], [145, 30, 180], [70, 240, 240], [240, 50, 230],
        [128, 128, 0], [128, 128, 128],
    ], dtype=np.uint8)

    def __init__(self, dataset, index, output_dir, scale=10, duration=350):
        self.dataset, self.index = dataset, index
        self.output_dir = Path(output_dir)
        self.scale, self.duration = scale, duration

    def _draw_frame(self, votes, step, label):
        pixels = np.zeros((*votes.shape, 3), dtype=np.uint8)
        living = votes >= 0
        pixels[living] = self.COLORS[votes[living]]
        frame = Image.fromarray(pixels).resize(
            (votes.shape[1] * self.scale, votes.shape[0] * self.scale),
            Image.Resampling.NEAREST,
        )
        # Une légende associe chaque couleur au chiffre correspondant.
        canvas = Image.new("RGB", (frame.width, frame.height + 67), "white")
        canvas.paste(frame, (0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.text((3, frame.height + 2), f"step {step} | label {label}", fill="black")
        for digit, color in enumerate(self.COLORS):
            x = 4 + digit * 27
            draw.rectangle((x, frame.height + 25, x + 10, frame.height + 35), fill=tuple(color))
            draw.text((x + 12, frame.height + 23), str(digit), fill="black")
        draw.text((4, frame.height + 44), "black = dead", fill="black")
        return canvas

    @torch.no_grad()
    def on_epoch_end(self, trainer, epoch, metrics):
        model = trainer.model
        image, label = self.dataset[self.index]
        grid = make_grid(image.unsqueeze(0), model.num_channels, trainer.device)
        frames = []

        def capture(step, current_grid):
            votes = model.votes(current_grid)[0].cpu().numpy()
            frames.append(self._draw_frame(votes, step, label))

        prediction, steps = trainer.predict(grid, on_step=capture)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"votes_epoch_{epoch:03d}.gif"
        frames[0].save(
            path, save_all=True, append_images=frames[1:],
            duration=self.duration, loop=0, optimize=False,
        )
        print(f"GIF : {path} | label={label}, prediction={prediction.item()}, steps={steps.item()}")
