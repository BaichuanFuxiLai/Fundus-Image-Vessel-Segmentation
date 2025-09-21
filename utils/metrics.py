# utils/metrics.py
# 常用评价指标：AUC, F1 (F-measure), Precision, Recall, Specificity, Sensitivity
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, confusion_matrix, roc_curve
import matplotlib.pyplot as plt
import os

def evaluate_predictions(y_true, y_prob, threshold=0.5, save_roc=None):
    # y_true, y_prob: 1D numpy arrays of flattened pixels within ROI
    if len(y_true) == 0:
        raise ValueError("Empty ground truth array")
    auc = float(roc_auc_score(y_true, y_prob))
    if save_roc:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        plt.figure(figsize=(5,5))
        plt.plot(fpr, tpr, label=f'AUC={auc:.4f}')
        plt.plot([0,1],[0,1],'--', color='gray')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC')
        plt.legend()
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_roc), exist_ok=True)
        plt.savefig(save_roc)
        plt.close()

    y_pred = (y_prob >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp + 1e-12)
    sensitivity = tp / (tp + fn + 1e-12)
    return {
        'AUC': auc,
        'F1': float(f1),
        'Precision': float(precision),
        'Recall': float(recall),
        'Specificity': float(specificity),
        'Sensitivity': float(sensitivity),
        'threshold': threshold
    }