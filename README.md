# Credit Card Fraud Detection

Binary classification of fraudulent credit card transactions on a highly imbalanced dataset (1.67% fraud). The final model is a **calibrated, Optuna-tuned LightGBM** classifier. A PyTorch MLP and a stacked ensemble were also built and evaluated, but neither beat LightGBM, so neither was used for the final submission.

The metric throughout is **PR-AUC (average precision)**, which is more informative than ROC-AUC or accuracy when the positive class is this rare.

## Dataset

| | |
|---|---|
| Training rows | 699,960 |
| Fraud cases | 11,689 (1.67%) |
| Raw columns | 24 (including `id` and the `is_fraud` target) |
| Missing values / duplicates | none |

Features cover transaction details (amount, hours since last transaction, 24h transaction count, time of day, day of week), card and customer attributes (card age, customer age, account balance, prior disputes), risk signals (`velocity_score`, `merchant_risk_score`, CVV retries), five categorical columns (`merchant_category`, `card_type`, `auth_method`, `channel`, `device_type`) and six boolean flags (foreign transaction, new merchant, VPN, IP country mismatch, billing/shipping mismatch, AI-generated scam attempt).

`train.csv` and `test.csv` are not included in this repository. Place them next to the notebook to run it.

## Approach

1. **Preprocessing:** `StandardScaler` on numeric features and `OneHotEncoder` on categorical and boolean features, inside a `ColumnTransformer`. The preprocessor is always fitted on training data only and then applied to validation and test data.
2. **Feature engineering:** 11 features derived row-wise (no target information, so no leakage across folds):
   - `log_amount`, `amount_to_balance`
   - `txn_per_hour`, `distance_per_hour`
   - `hour_sin`, `hour_cos`, `is_night`
   - `risk_x_velocity`, `amount_x_risk`
   - `disputes_per_card_year`
   - `red_flag_count` (number of boolean red flags plus CVV retries)
3. **Baseline:** LightGBM with `scale_pos_weight` and early stopping on PR-AUC, evaluated with stratified 5-fold cross-validation.
4. **Hyperparameter tuning:** Optuna (50 trials for LightGBM, 30 for the MLP with a TPE sampler and median pruner). Each trial is scored with 5-fold stratified CV on the training split. Studies are stored in SQLite (`optuna.db`) so they can be resumed.
5. **MLP:** a two-hidden-layer PyTorch network trained with a weighted BCE loss to handle the class imbalance, with AdamW and early stopping on PR-AUC.
6. **Stacking:** scikit-learn `StackingClassifier` with the tuned LightGBM and MLP as base learners (the MLP is wrapped in a small scikit-learn compatible class) and logistic regression as the meta-learner. It was evaluated on a stratified 10% holdout.
7. **Calibration and final model:** the tuned LightGBM is wrapped in `CalibratedClassifierCV` (sigmoid, 5 folds) and fitted on the full training data.

## Results

All scores are PR-AUC (average precision).

| Stage | Model | PR-AUC |
|---|---|---|
| 5-fold CV, default settings | LightGBM baseline (out-of-fold) | 0.4946 |
| Optuna, mean CV score | LightGBM (tuned) | 0.5101 |
| Optuna, mean CV score | MLP (tuned) | 0.4955 |
| 10% stratified holdout | LightGBM (tuned) | 0.4995 |
| 10% stratified holdout | Stacking (LightGBM + MLP) | 0.4952 |
| 10% stratified holdout | MLP (tuned) | 0.4815 |

The Optuna scores come from a different split (CV inside the training portion) than the holdout scores, so only compare numbers within the same row group.

## Why LightGBM was chosen over the MLP and stacking

- **MLP:** with identical features, the tuned MLP scored lower than the tuned LightGBM in both tuning (0.4955 vs 0.5101) and on the holdout (0.4815 vs 0.4995). It also takes much longer to train and tune.
- **Stacking:** combining the two did not help. On the same holdout the stack scored 0.4952, slightly below LightGBM alone at 0.4995, because the weaker MLP did not add useful signal and the extra complexity brought no gain.
- **Decision:** the simpler single model performed best, so the final submission uses LightGBM only. Note that the holdout has roughly 1,170 fraud cases, so small gaps between models are within the range of noise. The consistent ordering across both evaluations is what supports the choice.

## Final model

`CalibratedClassifierCV(LGBMClassifier(**best_params), cv=5)` fitted on all training data. Each of the 5 folds fits a LightGBM model and a sigmoid (Platt) calibrator, and predictions are averaged across the folds. Calibration makes the predicted probabilities more reliable (useful for choosing a decision threshold). It does not change the ranking of transactions much, so PR-AUC is expected to be close to the uncalibrated model.

Final predictions are written to `submission_calibration.csv`. The notebook also produces `submission_lgb.csv` (uncalibrated LightGBM) and `submission_stacking.csv` (stacked model) for comparison.

## Reproducing

```bash
pip install numpy pandas scikit-learn lightgbm torch optuna jupyter
jupyter notebook credit_card_fraud.ipynb
```

Place `train.csv` and `test.csv` in the same folder and run the notebook top to bottom. The Optuna cells are the slowest part (the MLP search in particular). If `optuna.db` already exists, completed trials are reused and only the missing ones run. The notebook uses a GPU for the MLP when one is available and falls back to CPU otherwise.

## Limitations and notes

- Hyperparameters were tuned on the training portion of the last outer fold (80% of the data), not the full dataset. The tuned parameters were then used for the final fit on all of it.
- The stacking holdout rows overlap with the data used for tuning, so holdout scores are slightly optimistic. This affects all models in the comparison similarly.
- The 10% holdout split is a single split without a fixed random seed, so its exact numbers will vary between runs.
- The notebook reports PR-AUC only. Calibration quality (for example, Brier score or reliability curves) was not measured.
