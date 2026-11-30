# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
#
# Copyright (C) 2026 Team 65, Hi!ckathon #7
# Licensed under the GNU Lesser General Public License v3.0 (see LICENSE and COPYING).

"""Small MLP baseline, compared with the gradient-boosting model (GBM) of pipeline.py.

Same conditions as the GBM: the 106 features of pipeline.feature_columns(), the NRC VAD lexicon
score as noisy label (= proxy) (nrc_V_mean, nrc_A_mean) and the same 10 % of held-out speeches. The MLP is
trained on CPU only, with the loss 1 - CCC. It optimises the CCC

Use:
    python mlp.py                                   # full training set
    python mlp.py --train data/sample_x_test.csv    # quick run on 10,000 speeches
    python mlp.py --test data/x_test_final.csv      # also write submission_mlp.csv
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

import pipeline

LABELS = ["nrc_V_mean", "nrc_A_mean"]  # noisy labels of pipeline.fit: valence, arousal
BATCH_SIZE = 1024
EPOCHS = 15
SEED = 0


def ccc(y, pred):
    """Lin's concordance correlation coefficient of each column of two torch tensors."""
    mean_y, mean_p = y.mean(0), pred.mean(0)
    cov = ((y - mean_y) * (pred - mean_p)).mean(0)
    return 2 * cov / (y.var(0, correction=0) + pred.var(0, correction=0) + (mean_y - mean_p) ** 2)


def to_matrix(x):
    """One-hot encode the parliament, the only non-numeric feature: 105 + 4 = 109 input columns."""
    return pd.get_dummies(x, columns=["source"], dtype=float).to_numpy(np.float32)


def inputs(scaler, x):
    """Standardised MLP inputs. A missing year (unparsable date) becomes 0, the mean year after scaling."""
    return np.nan_to_num(scaler.transform(to_matrix(x))).astype(np.float32)


def train_mlp(x, y):
    """Train a 2-hidden-layer MLP on mini-batches with the loss 1 - CCC, averaged over the 2 axes."""
    torch.manual_seed(SEED)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 128), nn.SiLU(), nn.Dropout(0.1),
        nn.Linear(128, 64), nn.SiLU(), nn.Dropout(0.1),
        nn.Linear(64, 2),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    n_batches = len(x) // BATCH_SIZE  # the last incomplete batch is skipped: its CCC would be too noisy
    for epoch in range(EPOCHS):
        start, total = time.time(), 0.0
        order = torch.randperm(len(x))
        for b in range(n_batches):
            idx = order[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
            loss = 1 - ccc(y[idx], model(x[idx])).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"epoch {epoch + 1:2d}: loss 1 - CCC = {total / n_batches:.4f} ({time.time() - start:.1f} s)")
    return model.eval()


def scores(name, seconds, y_true, y_pred):
    """R² and CCC of each axis against the lexicon score, on its original scale."""
    c = ccc(torch.from_numpy(y_true), torch.from_numpy(y_pred))
    row = {"model": name, "train time (s)": seconds}
    for i, axis in enumerate(["valence", "arousal"]):
        row[f"R2 {axis}"] = r2_score(y_true[:, i], y_pred[:, i])
        row[f"CCC {axis}"] = c[i].item()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", default="data/x_train_final.csv", help="feature CSV with the speeches to use")
    parser.add_argument("--test", help="optional feature CSV to predict, e.g. data/x_test_final.csv")
    parser.add_argument("--output", default="submission_mlp.csv", help="where to write the predictions")
    args = parser.parse_args()

    train = pipeline.load_data(args.train)
    features = pipeline.feature_columns(train)
    # same split as in pipeline.fit, hence the same held-out speeches (the R2 it prints match the
    # table). The split is random: copies of a repeated text fall on both sides, a bit optimistic.
    x_fit, x_val, y_fit, y_val = train_test_split(
        train[features], train[LABELS].to_numpy(), test_size=0.1, random_state=0
    )

    # GBM: the code of pipeline.py as is (its time also covers the blend statistics on all speeches)
    start = time.time()
    bundle = pipeline.fit(train)
    gbm_time = time.time() - start
    gbm_pred = np.column_stack([bundle["axes"][axis]["model"].predict(x_val) for axis in ("V", "A")])

    # MLP inputs, standardised with the statistics of the fit part only
    scaler = StandardScaler().fit(to_matrix(x_fit))
    x_fit_mlp, x_val_mlp = inputs(scaler, x_fit), inputs(scaler, x_val)
    # targets standardised too: the CCC is unchanged when y and the prediction get the same affine map
    y_mean, y_std = y_fit.mean(0), y_fit.std(0)
    start = time.time()
    model = train_mlp(x_fit_mlp, ((y_fit - y_mean) / y_std).astype(np.float32))
    mlp_time = time.time() - start
    with torch.no_grad():
        mlp_pred = model(torch.from_numpy(x_val_mlp)).numpy() * y_std + y_mean  # back to the lexicon scale

    table = pd.DataFrame([scores("GBM", gbm_time, y_val, gbm_pred), scores("MLP", mlp_time, y_val, mlp_pred)])
    print(f"\nheld-out speeches: {len(x_val)}, scores against the lexicon score")
    print(table.set_index("model").round(3).to_string())

    if args.test:  # submission: same blend as pipeline.predict, half lexicon score and half MLP
        test = pipeline.load_data(args.test)
        with torch.no_grad():
            mlp_test = model(torch.from_numpy(inputs(scaler, test[features]))).numpy() * y_std + y_mean
        lexicon = test[LABELS].to_numpy()
        blend = pipeline.LEXICON_WEIGHT * lexicon + (1 - pipeline.LEXICON_WEIGHT) * mlp_test
        # the CCC penalises flat predictions, so the blend gets the spread of the lexicon score back
        z = (blend - blend.mean(0)) / blend.std(0)
        sub = pd.DataFrame(np.clip(lexicon.mean(0) + z * lexicon.std(0), 0, 1), columns=list(pipeline.TARGETS))
        sub.insert(0, "id", test["id"].to_numpy())
        sub.to_csv(args.output, index=False, float_format="%.4f")
        print(f"{len(sub)} rows written to {args.output}")


if __name__ == "__main__":
    main()
