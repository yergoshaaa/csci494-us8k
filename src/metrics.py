"""E1: evaluation metrics shared by train.py, svm_baseline.py and aggregate.py.

compute(y_true, y_pred) returns accuracy, macro-F1, per-class F1 (classID order 0..9)
and the 10 x 10 confusion matrix (rows = true class, columns = predicted class).
"""
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

N_CLASSES = 10


def compute(y_true, y_pred, n_classes=N_CLASSES):
    labels = list(range(n_classes))
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, labels=labels, average='macro',
                                   zero_division=0)),
        'per_class_f1': [float(v) for v in f1_score(y_true, y_pred, labels=labels,
                                                    average=None, zero_division=0)],
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def macro_f1(y_true, y_pred, n_classes=N_CLASSES):
    return float(f1_score(y_true, y_pred, labels=list(range(n_classes)),
                          average='macro', zero_division=0))
