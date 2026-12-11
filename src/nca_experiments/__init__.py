def main() -> None:
    """Lance l’entraînement depuis la commande nca-experiments."""
    from .train_mnist import main as train_mnist

    train_mnist()
