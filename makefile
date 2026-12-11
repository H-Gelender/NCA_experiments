.PHONY: train

train:
	uv run --locked python -m nca_experiments.train_mnist $(ARGS)
