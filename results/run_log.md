# Raw outputs behind the paper (copied from HFactory runs on 2026-11-28)

## Data (x_train_final.csv, x_test_final.csv, y_test_zero.csv)
- train: 869896 rows x 218 columns; test: 372812 rows x 218 columns; ids train 0..869895, test 869896..1242707
- each source has 217474 train rows and 93203 test rows (assemblee, senat, uk_commons, us_congress)
- missing from the files: word TF-IDF/SVD family (tfidf_svd_*) and character TF-IDF/SVD family (char_tfidf_svd_*)
- years: assemblee 2007-2024, senat 1996-2026, uk_commons 1988-2019, us_congress 1994-2024; 3 train + 3 test assemblee rows have no date
- submission columns: id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean
- NRC lexicon word hits per train speech: share with 0 hits 0.0076, with 1 hit 0.0401, with <5 hits 0.2042; median 23 hits
- train nrc_V_mean sd by number of hits: 1 hit 0.1722, 50+ hits 0.0273

## fit.log (pipeline.py fit, Base CPU instance, 16 vCPU)
106 features, 869896 speeches
V: R2 against the lexicon score on held-out speeches = 0.552
A: R2 against the lexicon score on held-out speeches = 0.637
models saved to model.joblib in 76 s

## predict
10000 rows (sample_x_test.csv) written in 0.4 s (1.6 s wall clock with Python start-up)
372812 rows (x_test_final.csv) written in 7.9 s (9.1 s wall clock)
v3 test predictions: valence mean 0.5639 sd 0.0684; arousal mean 0.4597 sd 0.0545; correlation with v1 0.9488 (V), 0.9448 (A)
v1 test predictions: valence mean 0.5640 sd 0.0739; arousal mean 0.4593 sd 0.0565
v2 test predictions: valence sd 0.0239, arousal sd 0.0201

## v2 shrinkage parameters (k = within-speech word variance / between-speech variance)
V: assemblee 8.07, senat 7.45, uk_commons 27.94, us_congress 20.11
A: assemblee 4.21, senat 5.95, uk_commons 57.01, us_congress 39.78

## Interim leaderboard (HFactory, Lin's CCC, interim subset of the test set)
| version | valence | arousal |
| v1 lexicon score as is | 0.27 | 0.13 |
| v2 shrunk toward parliament mean | 0.12 | 0.06 |
| v3 gradient boosting, final | 0.24 | 0.15 |
| MLP 1-CCC loss (R. Ratajczyk, submitted 15:49-15:50) | 0.26 | 0.12 |
Best interim scores of other teams at the time: valence 0.83, arousal 0.72.

## Checks added after the independent review
- model.joblib: n_iter_ = 300 for both axes; early stopping was enabled (sklearn default 'auto') but did not stop training before 300 trees.
- HFactory compute panel: "No credits required for use of CPU instance" (Base CPU Instance).
- Full-precision arousal means (speeches of 20+ words, dated): assemblee 0.466604, senat 0.45649, uk_commons 0.469885, us_congress 0.473466
- Full-precision arousal sd: assemblee 0.019042, senat 0.025473, uk_commons 0.016864, us_congress 0.019922
- Full-precision arousal by cue (0 / 1): assemblee 0.466261 / 0.479355, senat 0.456463 / 0.467901, uk_commons 0.469882 / 0.472585, us_congress 0.473454 / 0.483869
- After the MLP submission (HFactory: 'If none is checked, the last one will be used by default'), v3 was re-selected as final on both boards at about 16:12 (toast 'Selected this submission as final').
