"""HyperAttentionDTI: validation-selected evaluation on the original row-wise folds."""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import (accuracy_score, auc, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from dataset import CustomDataSet, collate_fn
from hyperparameter import hyperparameter
from model import AttentionDTI
from pytorchtools import EarlyStopping

ROOT = Path(__file__).resolve().parent
METRICS = ("Accuracy", "Precision", "Recall", "AUC", "PRC")


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(records):
    if not records:
        raise ValueError("No records")
    summary = []
    for metric in METRICS:
        values = np.asarray([r[metric] for r in records], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite {metric}")
        summary.append(dict(metric=metric, n=len(values), mean=float(values.mean()),
                            std=float(values.std(ddof=0))))
    return summary


@torch.no_grad()
def initialize_weights(model):
    for param in model.parameters():
        if param.dim() > 1:
            nn.init.xavier_uniform_(param)
    # Xavier initialization also writes to the reserved padding rows.
    for embedding in (model.drug_embed, model.protein_embed):
        embedding.weight[embedding.padding_idx].zero_()


def make_optimizer(model, hp):
    weights, biases = [], []
    for name, param in model.named_parameters():
        (biases if 'bias' in name else weights).append(param)
    return torch.optim.AdamW(
        [{"params": weights, "weight_decay": hp.weight_decay},
         {"params": biases, "weight_decay": 0.0}], lr=hp.Learning_rate)


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    with torch.set_grad_enabled(training):
        for drug, protein, y in loader:
            y = y.to(device)
            if training:
                optimizer.zero_grad()
            loss = loss_fn(model(drug.to(device), protein.to(device)), y)
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item() * y.size(0)
            count += y.size(0)
    return total / count


def fit(model, train, valid, loss_fn, hp, folder, device):
    optimizer = make_optimizer(model, hp)
    early_stopping = EarlyStopping(folder, patience=hp.Patience)
    with (folder / "epochs.csv").open("w", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["epoch", "train_loss", "valid_loss", "lr", "no_improvement"])
        for epoch in range(1, hp.Epoch + 1):
            train_loss = run_epoch(model, train, loss_fn, device, optimizer)
            valid_loss = run_epoch(model, valid, loss_fn, device)
            early_stopping(valid_loss, model, epoch)
            log.writerow([epoch, train_loss, valid_loss, optimizer.param_groups[0]["lr"],
                          early_stopping.counter])
            stream.flush()
            print(f"Epoch {epoch}: train={train_loss:.6f} valid={valid_loss:.6f}")
            if early_stopping.early_stop:
                break
    torch.save(model.state_dict(), folder / "last_checkpoint.pth")
    early_stopping.restore(model)
    return dict(best_epoch=early_stopping.best_epoch, last_epoch=epoch,
                best_valid_loss=early_stopping.val_loss_min)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    labels, probabilities = [], []
    for drug, protein, y in loader:
        logits = model(drug.to(device), protein.to(device))
        probabilities.append(logits.softmax(dim=1).cpu())
        labels.append(y)
    probs = torch.cat(probabilities).numpy()
    return torch.cat(labels).numpy(), probs.argmax(axis=1), probs[:, 1]


def calculate_metrics(y, pred, score):
    if len(np.unique(y)) != 2:
        raise ValueError("AUC requires both classes")
    precision, recall, _ = precision_recall_curve(y, score)
    return dict(Accuracy=accuracy_score(y, pred),
                Precision=precision_score(y, pred, zero_division=0),
                Recall=recall_score(y, pred, zero_division=0),
                AUC=roc_auc_score(y, score), PRC=auc(recall, precision))


def evaluate_best(model, test, device, folder, test_ids, compare_last=False):
    y, pred, score = predict(model, test, device)
    metrics = calculate_metrics(y, pred, score)
    columns = dict(source_line=np.asarray(test_ids)+1, label=y, best_prediction=pred,
                   best_score=score)
    if compare_last:
        # Diagnostics only. The selected checkpoint and primary metrics are fixed.
        state = torch.load(folder / "last_checkpoint.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        last_y, last_pred, last_score = predict(model, test, device)
        if not np.array_equal(last_y, y):
            raise ValueError("Test order changed")
        columns.update(last_prediction=last_pred, last_score=last_score)
        write_csv(folder / "comparison.csv",
                  [dict(checkpoint="best", **metrics),
                   dict(checkpoint="last", **calculate_metrics(last_y, last_pred, last_score))])
        model.load_state_dict(torch.load(folder / "valid_best_checkpoint.pth",
                                         map_location="cpu", weights_only=True), strict=True)
    if len(y) != len(test_ids):
        raise ValueError("Missing predictions")
    with (folder / "test_predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns.keys())
        writer.writerows(zip(*columns.values()))
    return metrics


def split_folds(n, seed, validation_fraction):
    order = np.arange(n)
    np.random.RandomState(seed).shuffle(order)
    size = n // 5
    for fold in range(5):
        start = fold * size
        end = start + size if fold < 4 else n
        pool = np.concatenate((order[:start], order[end:]))
        n_valid = int(len(pool) * validation_fraction)
        generator = torch.Generator().manual_seed(seed + fold)
        perm = torch.randperm(len(pool), generator=generator).numpy()
        yield pool[perm[:-n_valid]], pool[perm[-n_valid:]], order[start:end]


def save_settings(path, args, hp, model, loss_fn, device):
    config = dict(
        dataset=args.dataset, seed=args.seed, optimizer="AdamW",
        lr=hp.Learning_rate, weight_decay=hp.weight_decay, bias_decay=0,
        batch_size=hp.Batch_size, patience=hp.Patience, epochs=hp.Epoch,
        validation_fraction=hp.validation_split, compare_last=args.compare_last,
        device=str(device), model="HyperAttentionDTI",
        embedding_dim=model.dim, conv_channels=hp.conv_channels,
        drug_kernel=model.drug_kernel, protein_kernel=model.protein_kernel,
        drug_max_length=model.drug_MAX_LENGH, protein_max_length=model.protein_MAX_LENGH,
        attention_activation=type(model.relu).__name__, attention_fusion="addition",
        attention_dim=model.attention_layer.out_features, attention_mask=False,
        fc_layers=[layer.out_features for layer in (model.fc1, model.fc2, model.fc3, model.out)],
        leaky_relu_slope=model.leaky_relu.negative_slope, dropout=model.dropout1.p,
        padding_embedding_zero=True, loss_function=type(loss_fn).__name__,
        class_weights=None,
    )
    path.write_text(json.dumps(config, indent=2))


def main(args):
    hp = hyperparameter()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    # Eq. (8): unweighted binary cross-entropy with two output logits.
    loss_fn = nn.CrossEntropyLoss()
    rows = (ROOT/"data"/(args.dataset+".txt")).read_text(encoding="utf-8-sig").strip().splitlines()
    data = CustomDataSet(rows)
    out = args.output / args.dataset / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for fold, (tr, va, te) in enumerate(split_folds(len(data), args.seed, hp.validation_split), 1):
        seed = args.seed + fold - 1
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        folder = out / f"fold_{fold}"
        folder.mkdir()
        np.savez_compressed(folder/"indices.npz", train=tr, valid=va, test=te)
        def loader(indices, shuffle=False):
            return DataLoader(Subset(data, indices.tolist()), batch_size=hp.Batch_size,
                              shuffle=shuffle, collate_fn=collate_fn)
        model = AttentionDTI(hp).to(device)
        initialize_weights(model)
        if fold == 1:
            save_settings(out / "settings.json", args, hp, model, loss_fn, device)
        history = fit(model, loader(tr, True), loader(va), loss_fn, hp, folder, device)
        metrics = evaluate_best(model, loader(te), device, folder, te, args.compare_last)
        records.append(dict(fold=fold, **history, **metrics))
        write_csv(out/"fold_metrics.csv", records)
    summary = summarize(records)
    write_csv(out/"summary.csv", summary)
    for row in summary:
        print("{metric}: {mean:.6f} +/- {std:.6f}".format(**row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["KIBA", "Davis", "DrugBank"], default="KIBA")
    parser.add_argument("--output", type=Path, default=ROOT/"Results")
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--compare-last", action="store_true")
    main(parser.parse_args())
