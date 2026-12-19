import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

CLASS_NAMES = ["Baseline", "Stress", "Amusement"]
LABEL_TO_IDX = {1: 0, 2: 1, 3: 2}


def apply_per_subject_zscore(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """
    Standardize each feature within each subject using that subject's own windows.
    No labels or cross-subject statistics are used (zero train-test leakage).
    """
    df_norm = df.copy()
    for subj, grp in df_norm.groupby("Subject"):
        means = grp[feature_cols].mean()
        stds = grp[feature_cols].std().replace(0, 1.0).fillna(1.0)
        df_norm.loc[grp.index, feature_cols] = (grp[feature_cols] - means) / stds
    return df_norm


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray = None) -> dict:
    """Compute comprehensive multiclass classification metrics."""
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced_Acc": balanced_accuracy_score(y_true, y_pred),
        "Macro_Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro_Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro_F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    if y_prob is not None:
        try:
            metrics["ROC_AUC_OvR"] = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
        except ValueError:
            metrics["ROC_AUC_OvR"] = np.nan
    else:
        metrics["ROC_AUC_OvR"] = np.nan
    return metrics


def plot_confusion_matrices(cm_dict: dict, save_path, suptitle: str = "Confusion Matrices (LOSO)"):
    """Plot side-by-side row-normalized confusion matrices."""
    n = len(cm_dict)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.5))
    if n == 1:
        axes = [axes]

    for ax, (title, cm) in zip(axes, cm_dict.items()):
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            vmin=0,
            vmax=1,
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            cbar=False,
            ax=ax,
        )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    plt.suptitle(suptitle, fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()