# Hi!ckathon #7 - Team 65

> The present code is developed during a contest called « HI!CKATHON » organized at the request of
> HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center

Code of team 65 for the Hi!ckathon #7 (Hi! PARIS, theme "AI & Democracy", 27-30 November 2026).
Official Hi!ckathon repository: https://github.com/hi-paris/Hickathon
Web page: https://jeremymbl.github.io/hickathon7-team65/ (source in `web/`, deployed by `.github/workflows/pages.yml`)

Team: Jérémy Moebel, Amine Benamar, Romain Ratajczyk, Annis Boumahdi.

## Task

Predict the valence and the arousal of parliamentary speeches (French Assemblée nationale and Sénat,
UK House of Commons, US Congress). The metric is Lin's concordance correlation coefficient (CCC).
No target is given for training.

## Method

The NRC VAD lexicon score of each speech (`nrc_V_mean`, `nrc_A_mean`) is used as a noisy label.
A `HistGradientBoostingRegressor` (300 trees) learns to predict it from 106 other features: text
statistics and punctuation, discourse markers in the original language and in English, transcription
cues (applause, laughter, interruptions), the chamber and the year.

- Lexicon-based features (`nrc_*`, `ctx_*`) are left out: they contain the label or come from the same lexicon.
- GloVe features are left out because pre-trained models are not allowed.
- The final prediction averages the lexicon score and the model output, then rescales it with the
  training-set mean and standard deviation of the lexicon score, since CCC penalises flat predictions.

Interim leaderboard scores:

| Version | Valence | Arousal |
|---|---|---|
| v1: lexicon score as is | 0.27 | 0.13 |
| v2: lexicon score shrunk toward the chamber mean | 0.12 | 0.06 |
| v3: gradient boosting + lexicon (final) | 0.24 | 0.15 |
| MLP with a 1 - CCC loss (`mlp.py`) | 0.26 | 0.12 |

## Usage

Python 3 (tested with 3.13) and the packages in `requirements.txt`.

```bash
python pipeline.py fit --train x_train_final.csv --model model.joblib
python pipeline.py predict --input x_test_final.csv --model model.joblib --output submission.csv --template y_test_zero.csv
```

Add `--nrows 10000` to either command to read only the first 10,000 rows of the input file, as in the code check:

```bash
python pipeline.py predict --input x_test_final.csv --nrows 10000 --model model.joblib --output predictions.csv
```

On the HFactory Base CPU instance (16 vCPU), `fit` takes 76 s and `predict` takes under 2 s on 10,000 rows.

The numbers and figures of the paper come from:

```bash
python analysis.py --train x_train_final.csv --test x_test_final.csv --model model.joblib --out results
python figures.py --results results --out docs
```

`results/` holds the aggregated tables (no speech text, no speaker names) and `results/run_log.md` the raw logs.
The contest data is not included: the rules forbid sharing it.

## License

GNU Lesser General Public License v3.0, see `LICENSE` and `COPYING`.
