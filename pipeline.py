# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
#
# Copyright (C) 2026 Team 65, Hi!ckathon #7
# Licensed under the GNU Lesser General Public License v3.0 (see LICENSE and COPYING).
"""Gradient-boosting model for the valence and arousal of parliamentary speeches.

No target is given for training, so the NRC VAD lexicon score of each speech is used as a
noisy label (weak supervision). A gradient-boosting model learns to predict it from the other
features (style, punctuation, discourse markers, parliament, year). The final prediction
averages the lexicon score and the model, and keeps the spread of the lexicon score.

Usage:
    python pipeline.py fit --train x_train_final.csv --model model.joblib
    python pipeline.py predict --input x_test_final.csv --model model.joblib --output submission.csv

Add --nrows 10000 to either command to read only the first 10,000 rows of the input file.

On the HFactory instance:
    cd ~/hickathon7-team65
    pip install -r requirements.txt
    DATA=~/hfactory_magic_folders/challenge_hi_ckathon
    python pipeline.py fit --train $DATA/x_train_final.csv --model ~/my_work/model.joblib
    python pipeline.py predict --input $DATA/x_test_final.csv --nrows 10000 \\
        --model ~/my_work/model.joblib --output ~/my_work/predictions.csv
"""

import argparse
import time

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

# submission column -> NRC VAD axis used as the noisy label
TARGETS = {"valence_chunks_weighted_mean": "V", "arousal_chunks_weighted_mean": "A"}
PARLIAMENTS = ["assemblee", "senat", "uk_commons", "us_congress"]
# lexicon families would leak the label, GloVe is a pre-trained model (banned), TF-IDF families are absent
EXCLUDED_PREFIXES = ("nrc_", "ctx_", "glove_", "tfidf_", "char_tfidf_")
LEXICON_WEIGHT = 0.5


def load_data(path, nrows=None):
    """Read a feature CSV (only its first nrows rows if given) and prepare the date and parliament."""
    # the pyarrow engine is faster on full files but cannot stop after nrows rows
    df = pd.read_csv(path, nrows=nrows) if nrows else pd.read_csv(path, engine="pyarrow")
    df["year"] = pd.to_datetime(df["date"], errors="coerce").dt.year
    df["source"] = pd.Categorical(df["source"], categories=PARLIAMENTS)
    return df


def feature_columns(df):
    """All features except the text, the raw date and the excluded families."""
    skip = {"id", "clean_text", "date"}
    return [c for c in df.columns if c not in skip and not c.startswith(EXCLUDED_PREFIXES)]


def fit(train):
    """Train one model per axis on the lexicon score and store the statistics predict needs."""
    features = feature_columns(train)
    bundle = {"features": features, "axes": {}}
    print(f"{len(features)} features, {len(train)} speeches")
    for axis in TARGETS.values():
        lexicon = train[f"nrc_{axis}_mean"]
        x_fit, x_val, y_fit, y_val = train_test_split(train[features], lexicon, test_size=0.1, random_state=0)
        model = HistGradientBoostingRegressor(max_iter=300, categorical_features="from_dtype", random_state=0)
        model.fit(x_fit, y_fit)
        print(f"{axis}: R2 against the lexicon score on held-out speeches = {model.score(x_val, y_val):.3f}")
        blend = LEXICON_WEIGHT * lexicon + (1 - LEXICON_WEIGHT) * model.predict(train[features])
        bundle["axes"][axis] = {
            "model": model,
            "blend_mean": blend.mean(),
            "blend_std": blend.std(),
            "lexicon_mean": lexicon.mean(),
            "lexicon_std": lexicon.std(),
        }
    return bundle


def predict(df, bundle):
    """Average lexicon score and model output, then rescale to the spread of the lexicon score."""
    out = pd.DataFrame({"id": df["id"]})
    for target, axis in TARGETS.items():
        stats = bundle["axes"][axis]
        model_score = stats["model"].predict(df[bundle["features"]])
        blend = LEXICON_WEIGHT * df[f"nrc_{axis}_mean"] + (1 - LEXICON_WEIGHT) * model_score
        # a flatter prediction is penalised by the CCC metric, so the lexicon spread is restored
        z = (blend - stats["blend_mean"]) / stats["blend_std"]
        out[target] = (stats["lexicon_mean"] + z * stats["lexicon_std"]).clip(0, 1)
    return out


def check_submission(sub, template_path, nrows=None):
    """Check that the ids and their order match the official template."""
    template = pd.read_csv(template_path, nrows=nrows)
    assert list(sub.columns) == list(template.columns), "wrong columns"
    assert sub["id"].equals(template["id"]), "ids differ from the template"
    assert sub.drop(columns="id").stack().between(0, 1).all(), "values outside [0, 1]"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_fit = sub.add_parser("fit", help="train the models on the training set")
    p_fit.add_argument("--train", required=True, help="x_train_final.csv")
    p_fit.add_argument("--model", required=True, help="where to save the trained models")
    p_pred = sub.add_parser("predict", help="predict valence and arousal for a feature file")
    p_pred.add_argument("--input", required=True, help="x_test_final.csv or sample_x_test.csv")
    p_pred.add_argument("--model", required=True, help="file saved by the fit command")
    p_pred.add_argument("--output", required=True, help="where to write the predictions")
    p_pred.add_argument("--template", help="optional y_test_zero.csv to validate the output against")
    for p in (p_fit, p_pred):
        p.add_argument("--nrows", type=int, help="only read the first N rows of the input file")
    args = parser.parse_args()

    start = time.time()
    if args.command == "fit":
        joblib.dump(fit(load_data(args.train, args.nrows)), args.model)
        print(f"models saved to {args.model} in {time.time() - start:.0f} s")
    else:
        preds = predict(load_data(args.input, args.nrows), joblib.load(args.model))
        if args.template:
            check_submission(preds, args.template, args.nrows)
        # 4 decimals is far finer than the model's precision and keeps the file small
        preds.to_csv(args.output, index=False, float_format="%.4f")
        print(f"{len(preds)} rows written to {args.output} in {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
