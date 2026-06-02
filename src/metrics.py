import numpy as np
# Note: do not import additional libraries to implement these functions


def compute_confusion_matrix(actual, predictions):
    """
    Given predictions (an N-length numpy vector) and actual labels (an N-length
    numpy vector), compute the confusion matrix. The confusion
    matrix for a binary classifier would be a 2x2 matrix as follows:

    [
        [true_negatives, false_positives],
        [false_negatives, true_positives]
    ]

    You do not need to implement confusion matrices for labels with more
    classes. You can assume this will always be a 2x2 matrix.

    Compute and return the confusion matrix.

    Args:
        actual (np.array): actual labels of length N
        predictions (np.array): predicted labels of length N

    Output:
        confusion_matrix (np.array): 2x2 confusion matrix between predicted and actual labels

    """

    if predictions.shape[0] != actual.shape[0]:
        raise ValueError("predictions and actual must be the same length!")

    tn = np.sum((actual == 0) & (predictions == 0))
    fp = np.sum((actual == 0) & (predictions == 1))
    fn = np.sum((actual == 1) & (predictions == 0))
    tp = np.sum((actual == 1) & (predictions == 1))
    
    confusion_matrix = np.array([[tn, fp], [fn, tp]])
    
    return confusion_matrix


def compute_accuracy(actual, predictions):
    """
    Given predictions (an N-length numpy vector) and actual labels (an N-length
    numpy vector), compute the accuracy:

    Hint: implement and use the compute_confusion_matrix function!

    Args:
        actual (np.array): predicted labels of length N
        predictions (np.array): predicted labels of length N

    Output:
        accuracy (float): accuracy
    """
    if predictions.shape[0] != actual.shape[0]:
        raise ValueError("predictions and actual must be the same length!")

    confusion_matrix = compute_confusion_matrix(actual, predictions)

    tn = confusion_matrix[0, 0]
    fp = confusion_matrix[0, 1]
    fn = confusion_matrix[1, 0]
    tp = confusion_matrix[1, 1]
    
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    
    return accuracy


def compute_precision_and_recall(actual, predictions, zero_division=0):
    """
    Given predictions (an N-length numpy vector) and actual labels (an N-length
    numpy vector), compute the precision and recall:

    https://en.wikipedia.org/wiki/Precision_and_recall

    You must account for the case where there's a division-by-zero. When this
    happens, return the value specified by the `zero_division` argument.

    Hint: implement and use the compute_confusion_matrix function!

    Args:
        actual (np.array): predicted labels of length N
        predictions (np.array): predicted labels of length N
        zero_division: what to return when the precision or recall formula
            result in a division-by-zero

    Output a tuple containing:
        precision (float): precision
        recall (float): recall
    """
    if predictions.shape[0] != actual.shape[0]:
        raise ValueError("predictions and actual must be the same length!")

    confusion_matrix = compute_confusion_matrix(actual, predictions)
    
    TN = confusion_matrix[0, 0]
    FP = confusion_matrix[0, 1]
    FN = confusion_matrix[1, 0]
    TP = confusion_matrix[1, 1]
    
    if (FP + TP) == 0:
        precision = zero_division
    else:
        precision = TP / (TP + FP)
    
    if (TP + FN) == 0:
        recall = zero_division
    else:
        recall = TP / (TP + FN)
    
    return precision, recall


def compute_f1_measure(actual, predictions, zero_division=0):
    """
    Given predictions (an N-length numpy vector) and actual labels (an N-length
    numpy vector), compute the F1-measure:

    https://en.wikipedia.org/wiki/Precision_and_recall#F-measure

    You must account for the case where there's a division-by-zero. When this
    happens, return the value specified by the `zero_division` argument.

    Hint: implement and use the compute_precision_and_recall function!

    Args:
        actual (np.array): predicted labels of length N
        predictions (np.array): predicted labels of length N
        zero_division: what to return when the F1 formula result in a
            division-by-zero

    Output:
        f1_measure (float): F1 measure of dataset (harmonic mean of precision and
        recall)
    """
    if predictions.shape[0] != actual.shape[0]:
        raise ValueError("predictions and actual must be the same length!")

    precision, recall = compute_precision_and_recall(actual, predictions, zero_division)
    
    if (precision + recall) == 0:
        f1 = zero_division
    else:
        f1 = 2 * (precision * recall) / (precision + recall)
    
    return f1
