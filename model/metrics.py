
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_curve, precision_recall_curve, auc
from torchmetrics.functional import mean_squared_error, mean_absolute_error, spearman_corrcoef, pearson_corrcoef
from torchmetrics.regression import R2Score


plot_styles = {
    'prediction': 'blue',
    'baseline': 'orange',
}


def _empty_regression_metrics():
    return {
        'MSE': float('nan'),
        'RMSE': float('nan'),
        'MAE': float('nan'),
        'PCC': float('nan'),
        'SCC': float('nan'),
        'R2': float('nan')
    }


def _empty_binary_metrics():
    return {
        'Accuracy': float('nan'),
        'Precision': float('nan'),
        'Recall': float('nan'),
        'F1': float('nan'),
        'AUROC': float('nan'),
        'AUPR': float('nan'),
    }



def Metrics_AUROC(target, pred, method_name=None, ax=None):
    """Calculate AUROC metric for binary classification.
    Args:
        target (list or np.array): ground truth labels (0 or 1)
        pred (list or np.array): predicted scores
    Returns:
        auroc (float): AUROC score
    """
    fpr, tpr, _ = roc_curve(target, pred)
    auroc = auc(fpr, tpr)
    if ax is not None:
        ax.plot(
            fpr, tpr, 
            color=plot_styles.get(method_name, None),
            label=f'{method_name} AUROC={auroc:.3f}'
        )
        ax.plot([0, 1], [0, 1], color='gray', linestyle='--')
        ax.set_title('ROC Curve')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_xlim([-0.001, 1])
        ax.set_ylim([-0.001, 1])
        ax.legend()

    return auroc


def Metrics_AUPR(target, pred, method_name=None, ax=None):
    """Calculate AUPR metric for binary classification.
    Args:
        target (list or np.array): ground truth labels (0 or 1)
        pred (list or np.array): predicted scores
    Returns:
        aupr (float): AUPR score
    """
    precision, recall, _ = precision_recall_curve(target, pred)
    aupr = auc(recall, precision)
    if ax is not None:
        ax.plot(
            recall, precision, 
            color=plot_styles.get(method_name, None),
            linewidth=2,
            label=f'{method_name} AUPR={aupr:.3f}'
        )
        ax.set_title('Precision-Recall Curve')
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_xlim([-0.001, 1])
        ax.set_ylim([-0.001, 1])
        ax.legend()

    return aupr



def Metrics_regression(target, pred, method_name=None, ax=None):
    if isinstance(pred, torch.Tensor):
        pred = pred.clone().detach()
        target = target.clone().detach()
    else:
        pred = torch.tensor(pred)
        target = torch.tensor(target)
    mask = ~torch.isnan(target)
    pred = pred[mask]
    target = target[mask]
    pred = pred.float()
    target = target.float()

    if target.numel() == 0:
        return _empty_regression_metrics()
    
    mse = mean_squared_error(pred, target).item()
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(pred, target).item()
    if target.numel() < 2:
        scc = float('nan')
        pcc = float('nan')
        r2 = float('nan')
    else:
        scc = spearman_corrcoef(pred, target).item()
        pcc = pearson_corrcoef(pred, target).item()
        r2 = R2Score()(pred, target).item()

    if ax is not None:
        ax.scatter(
            target.numpy(), pred.numpy(),
            color=plot_styles.get(method_name, None),
            label=method_name,
        )
        ax.set_xlabel('Target Values')
        ax.set_ylabel('Predicted Values')
        ax.set_title('Regression Prediction')
        ax.legend()

    metrics_regression = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'PCC': pcc,
        'SCC': scc,
        'R2': r2
    }
    return metrics_regression



def Metrics_classification(target, pred, method_name=None, ax=None, ax_pr=None):
    """Calculate classification metrics: AUROC, AUPR, Recall_at_certain_Precision.
    Args:
        target (list or np.array): ground truth labels (0 or 1)
        pred (list or np.array): predicted scores
    Returns:
        metrics (dict): dictionary containing AUROC, AUPR, Recall@95%Precision
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()
        target = target.cpu().numpy()
    else:
        pred = np.asarray(pred)
        target = np.asarray(target)
    mask = ~np.isnan(target)
    pred = pred[mask]
    target = target[mask]

    if target.size == 0:
        return _empty_binary_metrics()

    threshold = 0.5
    pred_label = (pred >= threshold).astype(int)
    accuracy = accuracy_score(target, pred_label)
    precision = precision_score(target, pred_label, zero_division=0)
    recall = recall_score(target, pred_label, zero_division=0)
    f1 = f1_score(target, pred_label, zero_division=0)

    if np.unique(target).size < 2:
        auroc = float('nan')
        aupr = float('nan')
    else:
        auroc = Metrics_AUROC(target, pred, method_name, ax=ax)
        aupr = Metrics_AUPR(target, pred, method_name, ax=ax_pr)

    metrics = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        "F1": f1,
        'AUROC': auroc,
        'AUPR': aupr,
    }
    return metrics



def Metrics_annotation(target, pred, method_name=None, ax=None, ax_pr=None):
    """Calculate annotation metrics: AUROC, AUPR, Recall_at_certain_Precision.
    Args:
        target (list<str>): ground truth labels (0 or 1)
        pred (list<str>): predicted scores
    Returns:
        metrics (dict): dictionary containing AUROC, AUPR
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()
        target = target.cpu().numpy()
    mask = ~target.isna()
    pred = pred[mask]
    target = target[mask]

    if len(target) == 0:
        return _empty_binary_metrics()

    # str to array
    pred_all = []
    for pred_str in pred:
        pred_array = np.array(pred_str.split(',')).astype(float)
        pred_all.append(pred_array)
    pred = np.concatenate(pred_all, axis=0)
    target_all = []
    for target_str in target:
        if ',' in target_str:
            target_array = np.array(target_str.split(',')).astype(float)
        else:
            target_array = np.array([int(c) for c in target_str]).astype(float)
        target_all.append(target_array)
    target = np.concatenate(target_all, axis=0)

    threshold = 0.5
    pred_label = (pred >= threshold).astype(int)
    accuracy = accuracy_score(target, pred_label)
    precision = precision_score(target, pred_label, zero_division=0)
    recall = recall_score(target, pred_label, zero_division=0)
    f1 = f1_score(target, pred_label, zero_division=0)

    if np.unique(target).size < 2:
        auroc = float('nan')
        aupr = float('nan')
    else:
        auroc = Metrics_AUROC(target, pred, method_name, ax=ax)
        aupr = Metrics_AUPR(target, pred, method_name, ax=ax_pr)

    metrics = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        "F1": f1,
        'AUROC': auroc,
        'AUPR': aupr,
    }
    return metrics




def metric2string(metrics: dict, filter_metrics=None):
    if filter_metrics is not None:
        metrics = {k: v for k, v in metrics.items() if k in filter_metrics}
    metric_string = ''.join([f'{k}: {v:.3f}; ' for k, v in metrics.items()])

    return metric_string



def avg_metric_over_tasks(metrics_per_task, task_type, over_metric_reg='PCC', over_metric_cls='F1'):
    avg_metric = []
    for task in metrics_per_task:
        if task_type[task] == 'regression':
            avg_metric.append(metrics_per_task[task][over_metric_reg])
        else:
            avg_metric.append(metrics_per_task[task][over_metric_cls])
    avg_metric = np.mean(avg_metric)
    return avg_metric
