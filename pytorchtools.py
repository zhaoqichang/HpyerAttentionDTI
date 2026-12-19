"""Checkpoint the first epoch with the lowest validation loss."""
import math
from pathlib import Path
import torch


class EarlyStopping:
    def __init__(self, savepath, patience=20, verbose=False, delta=0, num_n_fold=0):
        if patience < 1 or delta < 0:
            raise ValueError("Invalid patience or delta")
        self.path = Path(savepath) / "valid_best_checkpoint.pth"
        self.patience = patience
        self.delta = delta
        self.verbose = verbose
        self.counter = 0
        self.val_loss_min = math.inf
        self.best_epoch = None
        self.early_stop = False

    def __call__(self, val_loss, model, num_epoch):
        if not math.isfinite(val_loss):
            raise ValueError("Non-finite validation loss")
        if val_loss < self.val_loss_min - self.delta:
            torch.save(model.state_dict(), self.path)
            self.val_loss_min = val_loss
            self.best_epoch = num_epoch
            self.counter = 0
            if self.verbose:
                print(f"New best validation loss {val_loss:.6f} at epoch {num_epoch}")
        else:
            self.counter += 1
        self.early_stop = self.counter >= self.patience

    def restore(self, model):
        if self.best_epoch is None:
            raise RuntimeError("No checkpoint saved by this training run")
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
