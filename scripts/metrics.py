"""
metrics.py — Evaluation metric for Jane Street competition.

The competition metric is the weighted Pearson correlation between
predicted responder_6 and actual responder_6, where each row is
weighted by the 'weight' column.

Weighted Pearson formula:
  Given predictions y_hat, targets y, and weights w (all length N):

  w_bar  = sum(w) / N                        (mean weight — used for centering)
  y_bar  = sum(w * y) / sum(w)               (weighted mean of y)
  yh_bar = sum(w * y_hat) / sum(w)           (weighted mean of y_hat)

  cov    = sum(w * (y - y_bar) * (y_hat - yh_bar)) / sum(w)
  var_y  = sum(w * (y - y_bar)^2) / sum(w)
  var_yh = sum(w * (y_hat - yh_bar)^2) / sum(w)

  r = cov / sqrt(var_y * var_yh)

This equals the standard Pearson correlation of sqrt(w) * y vs sqrt(w) * y_hat
(i.e., weight-scaling the observations), which is the formulation Kaggle uses.
"""

import numpy as np


def weighted_pearson(y_true: np.ndarray,
                     y_pred: np.ndarray,
                     weights: np.ndarray) -> float:
    """
    Compute the weighted Pearson correlation between y_true and y_pred.

    This is the primary evaluation metric for the Jane Street competition.
    Higher is better; 0 means no predictive signal; 1 is perfect correlation.

    Args:
        y_true:   Array of ground truth responder_6 values. Shape (N,).
        y_pred:   Array of predicted responder_6 values. Shape (N,).
        weights:  Array of sample weights (the 'weight' column). Shape (N,).
                  Must be non-negative. Rows with weight=0 do not contribute.

    Returns:
        float: Weighted Pearson correlation in [-1, 1].
               Returns 0.0 if either y_true or y_pred has zero weighted variance.

    Example:
        >>> import numpy as np
        >>> y_true = np.array([1.0, -1.0, 0.5])
        >>> y_pred = np.array([0.8, -0.9, 0.4])
        >>> weights = np.array([1.0, 2.0, 1.0])
        >>> r = weighted_pearson(y_true, y_pred, weights)
        >>> assert 0.99 < r <= 1.0   # near-perfect correlation
    """
    # Cast to float64 for numerical stability in the sums
    y     = np.asarray(y_true,   dtype=np.float64)
    yh    = np.asarray(y_pred,   dtype=np.float64)
    w     = np.asarray(weights,  dtype=np.float64)

    # Weight-normalized means
    w_sum  = w.sum()
    if w_sum == 0:
        return 0.0

    y_bar  = (w * y).sum()  / w_sum
    yh_bar = (w * yh).sum() / w_sum

    # Centered residuals
    dy  = y  - y_bar
    dyh = yh - yh_bar

    # Weighted covariance and variances
    cov    = (w * dy  * dyh).sum()
    var_y  = (w * dy  * dy ).sum()
    var_yh = (w * dyh * dyh).sum()

    denom = np.sqrt(var_y * var_yh)
    if denom == 0:
        return 0.0

    return float(cov / denom)


def lgbm_weighted_pearson_eval(y_pred, dataset):
    """
    LightGBM custom evaluation function for weighted Pearson correlation.

    LightGBM calls this with (y_pred, dataset) at each evaluation round.
    Returns: (metric_name, metric_value, is_higher_better)

    Args:
        y_pred:  Predictions from the model (numpy array).
        dataset: LightGBM Dataset containing labels and weights.
    """
    y_true  = dataset.get_label()
    weights = dataset.get_weight()

    if weights is None:
        weights = np.ones_like(y_true)

    score = weighted_pearson(y_true, y_pred, weights)
    return "weighted_pearson", score, True   # True = higher is better


if __name__ == "__main__":
    # Quick unit test
    np.random.seed(42)
    n = 10_000
    y_true   = np.random.randn(n)
    weights  = np.abs(np.random.randn(n)) + 0.1

    # Perfect prediction should give ~1.0
    r_perfect = weighted_pearson(y_true, y_true, weights)
    print(f"Perfect prediction:  r = {r_perfect:.6f}  (expect ~1.0)")

    # Noise prediction should give ~0.0
    y_noise  = np.random.randn(n)
    r_noise  = weighted_pearson(y_true, y_noise, weights)
    print(f"Random noise pred:   r = {r_noise:.6f}  (expect ~0.0)")

    # Flipped prediction should give ~-1.0
    r_flip   = weighted_pearson(y_true, -y_true, weights)
    print(f"Sign-flipped pred:   r = {r_flip:.6f}  (expect ~-1.0)")

    # Noisy version of truth should give moderate positive
    y_noisy_truth = y_true + 0.5 * np.random.randn(n)
    r_noisy  = weighted_pearson(y_true, y_noisy_truth, weights)
    print(f"Noisy truth pred:    r = {r_noisy:.6f}  (expect ~0.8+)")

    assert abs(r_perfect - 1.0) < 1e-9, "Perfect prediction test failed"
    assert abs(r_flip - (-1.0)) < 1e-9, "Flipped prediction test failed"
    print("\n✅ All metric tests passed.")
