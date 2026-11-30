# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
#
# Copyright (C) 2026 Team 65, Hi!ckathon #7
# Licensed under the GNU Lesser General Public License v3.0 (see LICENSE and COPYING).
"""Numbers behind the paper: parliament comparison and feature importance.

Predicts valence and arousal for every train and test speech with the trained model, then writes
small aggregated tables (no speech text, no speaker) to the output folder.

Usage: python analysis.py --train x_train_final.csv --test x_test_final.csv --model model.joblib --out results
"""

import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from pipeline import TARGETS, load_data, predict

MIN_WORDS = 20  # shorter speeches are mostly procedure ("La parole est à ...")


def add_predictions(df, bundle):
    """Attach predicted valence (V) and arousal (A) and the word count to each speech."""
    preds = predict(df, bundle)
    for target, axis in TARGETS.items():
        df[axis] = preds[target].values
    df["words"] = np.expm1(df["log_n_words"]).round()
    return df


def ols(df, y):
    """OLS of y on parliament dummies (UK Commons as reference), year and log word count."""
    x = pd.get_dummies(df["source"], dtype=float).drop(columns="uk_commons")
    x["year_minus_2010"] = df["year"] - 2010
    x["log_words"] = np.log(df["words"])
    x["const"] = 1.0
    xv, yv = x.values, df[y].values
    beta, *_ = np.linalg.lstsq(xv, yv, rcond=None)
    resid = yv - xv @ beta
    cov = resid.var(ddof=xv.shape[1]) * np.linalg.inv(xv.T @ xv)
    return pd.DataFrame({"axis": y, "term": x.columns, "coef": beta, "se": np.sqrt(np.diag(cov))})


def importance(train, bundle, axis, n=20000):
    """Permutation importance of the gradient-boosting model on held-out speeches."""
    feats = bundle["features"]
    # same split as in pipeline.fit, so these speeches were not used for training
    _, x_val, _, y_val = train_test_split(
        train[feats], train[f"nrc_{axis}_mean"], test_size=0.1, random_state=0
    )
    x_val, y_val = x_val.iloc[:n], y_val.iloc[:n]
    model = bundle["axes"][axis]["model"]
    res = permutation_importance(model, x_val, y_val, n_repeats=3, random_state=0, n_jobs=-1)
    out = pd.DataFrame({"axis": axis, "feature": feats, "importance": res.importances_mean})
    return out.sort_values("importance", ascending=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    bundle = joblib.load(args.model)
    # the speech text is not needed here and takes most of the memory
    train = load_data(args.train).drop(columns="clean_text")
    test = load_data(args.test).drop(columns="clean_text")
    speeches = pd.concat(
        [add_predictions(train.copy(), bundle), add_predictions(test, bundle)], ignore_index=True
    )

    g = speeches.groupby("source", observed=True)
    summary = pd.DataFrame(
        {
            "speeches": g.size(),
            "share_short": g["words"].apply(lambda w: (w < MIN_WORDS).mean()),
            "share_interruption_cue": g["interruption_cue_present"].mean(),
            "first_year": g["year"].min(),
            "last_year": g["year"].max(),
        }
    )
    summary.round(4).to_csv(f"{args.out}/parliaments.csv")

    # six Assemblée speeches have no date
    long = speeches[(speeches["words"] >= MIN_WORDS) & speeches["year"].notna()]
    g = long.groupby("source", observed=True)
    emotion = pd.DataFrame(
        {
            "speeches": g.size(),
            "V_mean": g["V"].mean(),
            "V_sd": g["V"].std(),
            "A_mean": g["A"].mean(),
            "A_sd": g["A"].std(),
        }
    )
    emotion.round(4).to_csv(f"{args.out}/emotion_by_parliament.csv")

    by_year = long.groupby(["source", "year"], observed=True).agg(
        speeches=("V", "size"), V=("V", "mean"), A=("A", "mean")
    )
    by_year[by_year["speeches"] >= 500].round(4).to_csv(f"{args.out}/emotion_by_parliament_year.csv")

    trends = []
    for source, df in long.groupby("source", observed=True):
        for axis in TARGETS.values():
            slope = np.polyfit(df["year"], df[axis], 1)[0]
            trends.append({"source": source, "axis": axis, "change_per_decade": round(10 * slope, 4)})
    pd.DataFrame(trends).to_csv(f"{args.out}/trends.csv", index=False)

    coefs = pd.concat([ols(long, axis) for axis in TARGETS.values()])
    coefs.round(5).to_csv(f"{args.out}/ols.csv", index=False)

    cue = long.groupby(["source", "interruption_cue_present"], observed=True)["A"].agg(["mean", "size"])
    cue.round(4).to_csv(f"{args.out}/arousal_by_interruption_cue.csv")

    imp = pd.concat([importance(train, bundle, axis) for axis in TARGETS.values()])
    imp.round(5).to_csv(f"{args.out}/feature_importance.csv", index=False)
    print(f"tables written to {args.out}")


if __name__ == "__main__":
    main()
