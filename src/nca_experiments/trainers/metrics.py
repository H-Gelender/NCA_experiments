"""Comptage des votes, prédiction par consensus et métriques MNIST."""

import torch


def count_votes(votes):
    """Pour chaque image, compte les votes actifs dans les dix colonnes de chiffres."""
    votes = votes.flatten(1)
    living = votes >= 0
    counts = votes.new_zeros((votes.shape[0], 10))
    # Les cellules mortes (-1) ajoutent zéro dans la colonne du chiffre 0.
    counts.scatter_add_(1, votes.clamp_min(0), living.long())
    return counts


@torch.no_grad()
def predict_with_majority(model, initial_grid, threshold, max_steps, on_step=None, min_steps=1):
    """Renvoie le chiffre retenu et le pas d’arrêt pour chaque image du lot."""
    if not 0.5 <= threshold < 1:
        raise ValueError("threshold doit appartenir à [0.5, 1[")
    if not 1 <= min_steps <= max_steps:
        raise ValueError("Il faut des entiers tels que 1 <= min_steps <= max_steps")

    grid = initial_grid
    batch = grid.shape[0]
    predictions = torch.full((batch,), -1, dtype=torch.long, device=grid.device)
    stop_steps = torch.full_like(predictions, max_steps)
    pending = torch.ones_like(predictions, dtype=torch.bool)

    for step in range(1, max_steps + 1):
        next_grid = model(grid, steps=1)
        grid = torch.where(pending[:, None, None, None], next_grid, grid)

        if step >= min_steps:
            counts = count_votes(model.votes(grid))
            top_count, digit = counts.max(dim=1)
            reached = pending & (top_count > threshold * counts.sum(dim=1))
            predictions = torch.where(reached, digit, predictions)
            stop_steps = torch.where(reached, step, stop_steps)
            pending = pending & ~reached

        if on_step is not None:
            on_step(step, grid)
        if step >= min_steps and not pending.any():
            break
    return predictions, stop_steps


def metrics_at_train_step(model, grid, labels):
    """Renvoie les totaux d’un lot, à additionner sur le jeu évalué."""
    counts = count_votes(model.votes(grid))
    num_active = counts.sum(dim=1)
    has_votes = num_active > 0

    top_count, top_digit = counts.max(dim=1)
    unique_winner = (counts == top_count[:, None]).sum(dim=1) == 1
    correct_winner = unique_winner & (top_digit == labels) & has_votes

    correct_votes = counts.gather(1, labels[:, None]).squeeze(1)
    local_fractions = correct_votes / num_active.clamp_min(1)

    # La somme et la moyenne des scores classent les chiffres dans le même ordre.
    scores = grid[..., model.SCORES]
    active = grid[..., model.ACTIVE] > 0.5
    score_sums = (scores * active.unsqueeze(-1)).sum(dim=(1, 2))
    correct_mean = (score_sums.argmax(dim=1) == labels) & has_votes

    return {
        "vote_correct": correct_winner.sum().item(),
        "valid_images": has_votes.sum().item(),
        "mean_correct": correct_mean.sum().item(),
        "local_fraction_sum": local_fractions[has_votes].sum().item(),
    }
