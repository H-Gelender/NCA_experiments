"""Entraînement MNIST. Lancement avec `python -m nca_experiments.train_mnist`."""

import argparse
import json
import math
import tempfile
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

from .callbacks import BestCheckpoint, CSVHistory, VoteGifCallback
from .models import MNISTNCA, make_grid
from .trainers import NCATrainer


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Entraîner le NCA sur MNIST et tester la meilleure époque de validation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Données MNIST.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/mnist_nca"),
                        help="Dossier parent des exécutions.")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="Appareil de calcul.")
    parser.add_argument("--seed", type=int, default=42, help="Graine du découpage et de l’apprentissage.")
    parser.add_argument("--epochs", type=int, default=50, help="Nombre d’époques.")
    parser.add_argument("--batch-size", type=int, default=64, help="Images par lot.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Taux d’apprentissage Adam.")
    parser.add_argument("--validation-size", type=int, default=5000, help="Images réservées à la validation.")
    parser.add_argument("--num-channels", type=int, default=18, help="Canaux de la grille, mémoire incluse.")
    parser.add_argument("--train-steps", type=int, default=8, help="Pas avant le calcul de la perte locale.")
    parser.add_argument("--min-steps", type=int, help="Premier pas du vote, par défaut égal à train-steps.")
    parser.add_argument("--max-steps", type=int, default=30, help="Dernier pas du vote.")
    parser.add_argument("--threshold", type=float, default=0.9, help="Fraction de votes à dépasser.")
    args = parser.parse_args(argv)
    if args.min_steps is None:
        args.min_steps = args.train_steps
    if not 1 <= args.train_steps <= args.min_steps <= args.max_steps:
        parser.error("Il faut 1 <= train-steps <= min-steps <= max-steps.")
    if min(args.epochs, args.batch_size, args.validation_size) < 1:
        parser.error("epochs, batch-size et validation-size doivent être positifs.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate doit être un nombre fini strictement positif.")
    if args.num_channels < MNISTNCA.MIN_CHANNELS or not 0.5 <= args.threshold < 1:
        parser.error("Il faut au moins 13 canaux et un seuil dans [0.5, 1[.")
    return args


def make_loaders(data_dir, batch_size=64, validation_size=5000, seed=42, device="cuda"):
    """Crée les lots MNIST en réservant une partie du jeu d’entraînement à la validation."""
    transform = ToTensor()
    full_train = MNIST(data_dir, train=True, download=True, transform=transform)
    test = MNIST(data_dir, train=False, download=True, transform=transform)
    if not 0 < validation_size < len(full_train):
        raise ValueError("Le découpage doit laisser au moins une image pour l’entraînement.")
    train, validation = random_split(
        full_train, [len(full_train) - validation_size, validation_size],
        generator=torch.Generator().manual_seed(seed),
    )
    options = dict(batch_size=batch_size, pin_memory=torch.device(device).type == "cuda")
    return (
        DataLoader(train, shuffle=True, **options),
        DataLoader(validation, **options),
        DataLoader(test, **options),
    )


def create_run_dir(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now().strftime("%Y%m%d-%H%M%S-")
    return Path(tempfile.mkdtemp(dir=output_dir, prefix=prefix))


def build_trainer(args, sample_image, validation_data, run_dir):
    architecture = dict(num_channels=args.num_channels, hidden_size=64, neighborhood_size=3)
    grid = make_grid(sample_image.unsqueeze(0), args.num_channels, args.device)[0]
    model = MNISTNCA(grid, **architecture)
    config = vars(args) | {"data_dir": str(args.data_dir), "output_dir": str(args.output_dir)}
    callbacks = [
        CSVHistory(run_dir / "history.csv"),
        BestCheckpoint(run_dir / "best.pt", architecture, config),
        VoteGifCallback(validation_data, index=0, output_dir=run_dir / "gifs"),
    ]
    return NCATrainer(
        model, args.device, learning_rate=args.learning_rate, train_steps=args.train_steps,
        min_steps=args.min_steps, max_steps=args.max_steps, threshold=args.threshold,
        callbacks=callbacks,
    )


def evaluate_best(trainer, test_loader, run_dir):
    """Recharge la meilleure époque de validation et enregistre ses résultats sur le test."""
    best = torch.load(run_dir / "best.pt", map_location=trainer.device, weights_only=True)
    trainer.model.load_state_dict(best["model_state_dict"])
    print(f"Évaluation sur le jeu de test avec les poids de l’époque {best['epoch']}.")
    result = {"epoch": best["epoch"], **trainer.test(test_loader)}
    with (run_dir / "test.json").open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def run(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponible. Utilisez --device cpu pour entraîner sur processeur.")
    torch.manual_seed(args.seed)
    train, validation, test = make_loaders(
        args.data_dir, args.batch_size, args.validation_size, args.seed, args.device,
    )
    run_dir = create_run_dir(args.output_dir)
    print(f"Résultats dans {run_dir.resolve()}", flush=True)
    print(f"Entraînement {len(train.dataset)} | validation {len(validation.dataset)} | "
          f"test {len(test.dataset)} | {args.device}", flush=True)
    sample_image, _ = train.dataset[0]
    trainer = build_trainer(args, sample_image, validation.dataset, run_dir)
    trainer.train(train, validation, epochs=args.epochs)
    evaluate_best(trainer, test, run_dir)
    return run_dir


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
