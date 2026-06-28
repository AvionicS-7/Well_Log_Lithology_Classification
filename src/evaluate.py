"""
Evaluation Module.
Computes performance metrics (accuracy, precision, recall, F1, confusion matrix,
and classification report for lithology classification models.
"""

from typing import Dict, Any
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)


def evaluate_classifier(
    y_true: pd.Series,
    y_pred: pd.Series,
    labels=None,
) -> Dict[str, Any]:
    """
    Evaluate a classification model.

    Parameters
    ----------
    y_true : pd.Series
        Ground truth labels.

    y_pred : pd.Series
        Predicted labels.

    labels : ignored
        Kept only for compatibility with the existing project.

    Returns
    -------
    Dict[str, Any]
        Dictionary containing evaluation metrics.
    """

    # Overall accuracy
    accuracy = accuracy_score(y_true, y_pred)

    # Macro metrics
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    # Weighted metrics
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # Automatically determine classes present
    classes = np.unique(np.concatenate([y_true, y_pred]))

    # Classification report
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )

    report_str = classification_report(
        y_true,
        y_pred,
        labels=classes,
        zero_division=0,
    )

    metrics = {
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "confusion_matrix": cm,
        "classification_report_dict": report_dict,
        "classification_report_str": report_str,
    }

    print("=" * 60)
    print("MODEL EVALUATION REPORT")
    print("=" * 60)
    print(f"Accuracy           : {accuracy:.4f}")
    print(f"Macro F1 Score     : {f1_macro:.4f}")
    print(f"Weighted F1 Score  : {f1_weighted:.4f}")
    print("=" * 60)
    print(report_str)

    return metrics


if __name__ == "__main__":

    y_true = pd.Series([30000, 30000, 65000, 70000, 70000])
    y_pred = pd.Series([30000, 65000, 65000, 70000, 30000])

    evaluate_classifier(y_true, y_pred)