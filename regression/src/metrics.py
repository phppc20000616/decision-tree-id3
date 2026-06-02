import numpy as np


def mean_squared_error(predictions, targets):
    """
    Mean squared error measures the average of the square of the errors (the
    average squared difference between the estimated values and what is
    estimated.

    Refer to the slides, or read more here:
      https://en.wikipedia.org/wiki/Mean_squared_error

    Do not import or use these packages: fairlearn, scipy, sklearn, sys, importlib.

    Args:
        predictions (np.ndarray): the predicted values, an array of shape (N, 1)
        targets (np.ndarray): the ground truth values, an array of shape (N, 1)

    Returns:
        MSE (float): the mean squared error across all predictions and targets
    """

    assert predictions.shape == targets.shape

    return np.mean((predictions - targets) ** 2)


def demographic_parity_difference(confusion_matrix_a, confusion_matrix_b):
    """
    A classifier satisfies demographic parity if the subjects in the protected
    and unprotected groups have equal probability of being assigned to the
    positive predicted class.
    https://en.wikipedia.org/wiki/Fairness_(machine_learning)#Definitions_based_on_predicted_outcome

    You can assume each confusion_matrix input is of shape (2, 2), where the
    entries are:
    [
        [true_negatives, false_positives],
        [false_negatives, true_positives]
    ]

    >>> demographic_parity_difference(
    ...     np.array([[10, 0], [0, 10]]), np.array([[10, 0], [0, 10]]))
    0.0

    >>> demographic_parity_difference(
    ...     np.array([[9, 13], [10, 18]]), np.array([[15, 14], [9, 12]]))
    0.1

    Args:
        confusion_matrix_a (np.ndarray): a 2x2 confusion matrix, for members of "group a"
        confusion_matrix_b (np.ndarray): a 2x2 confusion matrix, for members of "group b"

    Returns:
        DPD: The demographic parity difference between group a and group b

    """
    mat_a_shape = confusion_matrix_a.shape
    assert mat_a_shape == confusion_matrix_b.shape
    assert mat_a_shape == (2, 2)

    TN_a, FP_a = confusion_matrix_a[0, 0], confusion_matrix_a[0, 1]
    FN_a, TP_a = confusion_matrix_a[1, 0], confusion_matrix_a[1, 1]
    TN_b, FP_b = confusion_matrix_b[0, 0], confusion_matrix_b[0, 1]
    FN_b, TP_b = confusion_matrix_b[1, 0], confusion_matrix_b[1, 1]

    total_a = TN_a + FP_a + FN_a + TP_a
    total_b = TN_b + FP_b + FN_b + TP_b
    pred_a = TP_a + FP_a
    pred_b = TP_b + FP_b
    rate_a = pred_a / total_a
    rate_b = pred_b / total_b

    demographic_parity = abs(rate_a - rate_b)

    return demographic_parity


def equalized_odds_difference(confusion_matrix_a, confusion_matrix_b):
    """
    A classifier satisfies equalized odds if the subjects in the protected and
    unprotected groups have equal TPR and equal FPR
    https://en.wikipedia.org/wiki/Equalized_odds

    We define equalized odds difference (EOD) as the maximum absolute disparity between
    either false-positive rates or true-positive rates between groups.

    You can assume each confusion_matrix input is of shape (2, 2), where the
    entries are:
    [
        [true_negatives, false_positives],
        [false_negatives, true_positives]
    ]

    >>> equalized_odds_difference(
    ...     np.array([[10, 0], [0, 10]]), np.array([[10, 0], [0, 10]]))
    0.0

    >>> equalized_odds_difference(
    ...     np.array([[9, 13], [10, 18]]), np.array([[15, 14], [11, 10]]))
    0.1666666666666667

    Args:
        confusion_matrix_a (np.ndarray): a 2x2 confusion matrix, for members of "group a"
        confusion_matrix_b (np.ndarray): a 2x2 confusion matrix, for members of "group b"

    Returns:
        EOD: The equalized odds difference between group a and group b

    """
    mat_a_shape = confusion_matrix_a.shape
    assert mat_a_shape == confusion_matrix_b.shape
    assert mat_a_shape == (2, 2)

    TN_a, FP_a = confusion_matrix_a[0, 0], confusion_matrix_a[0, 1]
    FN_a, TP_a = confusion_matrix_a[1, 0], confusion_matrix_a[1, 1]
    TN_b, FP_b = confusion_matrix_b[0, 0], confusion_matrix_b[0, 1]
    FN_b, TP_b = confusion_matrix_b[1, 0], confusion_matrix_b[1, 1]
    
    TPR_a = TP_a / (TP_a + FN_a)
    TPR_b = TP_b / (TP_b + FN_b)
    FPR_a = FP_a / (FP_a + TN_a)
    FPR_b = FP_b / (FP_b + TN_b)
    
    TPR_diff = abs(TPR_a - TPR_b)
    FPR_diff = abs(FPR_a - FPR_b)
    
    equalized_odds = max(TPR_diff, FPR_diff)

    return equalized_odds
