"""Few-label classification, used to test what a representation carries (example 1).

A small convolutional network reads the genoMaps; a fully connected network of the same size reads the
expression vector. Both are trained on a few labelled cells and tested on held-out cells.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def n_parameters(model):
    return sum(p.numel() for p in model.parameters())


def budget(n_classes):
    """Parameter budget shared by the two classifiers (about 24,000)."""
    return 23520 + 65 * n_classes


def _widest(make, limit):
    state = torch.get_rng_state()                       # the search for the width uses up no random numbers
    width = 1
    while n_parameters(make(width + 1)) <= limit:
        width += 1
    torch.set_rng_state(state)
    return make(width)


def cnn(n_classes, grid=40):
    """Three blocks of 3 x 3 convolution, batch normalisation, GELU and 2 x 2 average pooling, then dropout and
    one linear layer from the flattened map to the classes; the widest network within the budget."""
    block = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.GELU(), nn.AvgPool2d(2)]   # noqa: E731
    make = lambda c: nn.Sequential(*block(1, c), *block(c, 2 * c), *block(2 * c, 4 * c), nn.Flatten(),     # noqa: E731
                                   nn.Dropout(0.5), nn.Linear(4 * c * (grid // 8) ** 2, n_classes))
    return _widest(make, budget(n_classes))


def mlp(n_genes, n_classes):
    """Two hidden layers of equal width, each followed by batch normalisation, GELU and dropout, then a linear
    layer to the classes; the widest network within the same budget."""
    layer = lambda i, o: [nn.Linear(i, o), nn.BatchNorm1d(o), nn.GELU(), nn.Dropout(0.5)]                # noqa: E731
    make = lambda h: nn.Sequential(*layer(n_genes, h), *layer(h, h), nn.Linear(h, n_classes))            # noqa: E731
    return _widest(make, budget(n_classes))


def split(labels, seed, n_labelled=300):
    """60 / 20 / 20 random split of the cells. Returns `n_labelled` labelled cells drawn from the first part
    in proportion to the classes (at least one per class) and the test cells (the last part)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(labels))
    train, test = order[:int(0.6 * len(labels))], order[int(0.8 * len(labels)):]
    classes, counts = np.unique(labels[train], return_counts=True)
    take = np.minimum(np.maximum(1, np.floor(n_labelled * counts / counts.sum()).astype(int)), counts)
    labelled = np.concatenate([rng.choice(train[labels[train] == c], k, replace=False) for c, k in zip(classes, take)])
    if len(labelled) < n_labelled:
        labelled = np.concatenate([labelled, rng.choice(np.setdiff1d(train, labelled), n_labelled - len(labelled),
                                                        replace=False)])
    return labelled[:n_labelled], test


def fit(make_model, to_input, X, labels, labelled, test, gene_dropout=0.0, steps=1500, batch=128, lr=3e-3):
    """Train a new model (`make_model()`) on the labelled cells and return its accuracy on the test cells.
    X (cells x genes, on the device) is turned into the model's input by `to_input`; `gene_dropout` is the
    fraction of genes set to zero in every training cell before that."""
    torch.manual_seed(0)
    model = make_model().to(device)
    labelled, test = torch.as_tensor(labelled, device=device), torch.as_tensor(test, device=device)
    n_batches = max(1, len(labelled) // batch)
    epochs = max(20, math.ceil(steps / n_batches))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    X_lab, y_lab = X[labelled], labels[labelled]
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(labelled), device=device)
        for b in range(n_batches):
            j = order[b * batch:(b + 1) * batch]
            x = F.dropout(X_lab[j], gene_dropout) if gene_dropout > 0 else X_lab[j]
            loss = F.cross_entropy(model(to_input(x)), y_lab[j])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        hit = torch.cat([model(to_input(X[test[k:k + 4096]])).argmax(1) == labels[test[k:k + 4096]]
                         for k in range(0, len(test), 4096)])
    return float(hit.float().mean())
