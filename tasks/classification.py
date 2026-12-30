import os
import numpy as np
import matplotlib.pyplot as plt
from . import _eval_protocols as eval_protocols
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
)
from sklearn.metrics import auc
import time
import datetime
import json
import joblib
from pathlib import Path

def eval_classification(
        model, train_data, train_labels, test_data, test_labels, output_dir, eval_protocol='linear', class_names=None,
        ):
    """
    Evaluate TS2Vec representations using a classification protocol.

    Returns:
        y_score: classifier scores for test samples
        eval_res: dictionary with classification metrics
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    assert train_labels.ndim == 1 or train_labels.ndim == 2
    train_repr = model.encode(train_data, encoding_window='full_series' if train_labels.ndim == 1 else None)
    test_repr = model.encode(test_data, encoding_window='full_series' if train_labels.ndim == 1 else None)

    if eval_protocol == 'linear':
        fit_clf = eval_protocols.fit_lr
    elif eval_protocol == 'svm':
        fit_clf = eval_protocols.fit_svm
    elif eval_protocol == 'knn':
        fit_clf = eval_protocols.fit_knn
    elif eval_protocol == 'rf':
        fit_clf = eval_protocols.fit_rf
    else:
        assert False, 'unknown evaluation protocol'

    def merge_dim01(array):
        return array.reshape(array.shape[0]*array.shape[1], *array.shape[2:])

    if train_labels.ndim == 2:
        train_repr = merge_dim01(train_repr)
        train_labels = merge_dim01(train_labels)
        test_repr = merge_dim01(test_repr)
        test_labels = merge_dim01(test_labels)

    classifier_training_start = time.perf_counter()
    clf = fit_clf(train_repr, train_labels)
    classifier_training_seconds = time.perf_counter() - classifier_training_start
    classifier_training_time = datetime.timedelta(seconds=classifier_training_seconds)
    
    with open(
        output_dir / 'classifier_training_time.txt',
        'w',
        encoding='utf-8'
    ) as f:
        f.write(f"Classifier training time: {classifier_training_time}\n")
    
    print(f"Classifier training time: {classifier_training_time}")
    
    joblib.dump(clf, output_dir / "classifier.joblib")
    
    classifier_config = {
        "classifier": type(clf).__name__,
        "parameters": clf.get_params()
    }
    with open(
        output_dir / 'classifier_config.json',
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(classifier_config, f, ensure_ascii=False, indent=4)

    y_pred = clf.predict(test_repr)

    if hasattr(clf, 'predict_proba'):
        y_score = clf.predict_proba(test_repr)
    else:
        y_score = clf.decision_function(test_repr)

    classes = np.asarray(clf.classes_)

    # Handle binary classification separately
    if y_score.ndim == 1:
        if len(classes) == 2:
            y_score = np.column_stack((-y_score, y_score))
        else:
            raise ValueError("Unexpected decision score dimensions")

    if y_score.shape[1] != len(classes):
        raise ValueError(
            f"Number of score columns ({y_score.shape[1]}) "
            f"does not match number of classes ({len(classes)})"
        )

    np.savez_compressed(
        output_dir / "predictions.npz",
        y_true=test_labels,
        y_pred=y_pred,
        y_score=y_score,
        classes=classes,
    )

    # Target class names
    if class_names is None:
        target_names = [str(c) for c in classes]

    elif isinstance(class_names, dict):
        target_names = [
            class_names.get(c, str(c)) for c in classes
        ]

    else:
        target_names = list(class_names)

        if len(target_names) != len(classes):
            raise ValueError(
                "class_names must contain one name per class"
            )

    # One-hot representation of true labels
    y_true_bin = (
        np.asarray(test_labels)[:, None] == classes[None, :]
    ).astype(int)

    if not set(np.unique(test_labels)).issubset(set(classes)):
        raise ValueError("Test contains unknown classes")

    # =================================================
    # 1. Accuracy
    # =================================================

    acc = accuracy_score(test_labels, y_pred)

    # =================================================
    # 2. AUPRC
    # =================================================

    auprc = average_precision_score(
        y_true_bin,
        y_score,
        average='macro'
    )

    # =================================================
    # 3. Confusion Matrix
    # =================================================

    cm = confusion_matrix(
        test_labels,
        y_pred,
        labels=classes
    )

    # =================================================
    # 4. Classification Report
    # =================================================

    report_text = classification_report(
        test_labels,
        y_pred,
        labels=classes,
        target_names=target_names,
        zero_division=0,
    )

    report_dict = classification_report(
        test_labels,
        y_pred,
        labels=classes,
        target_names=target_names,
        zero_division=0,
        output_dict=True,
    )

    # =================================================
    # 5. ROC-AUC: One-vs-Rest
    # =================================================

    roc_auc_per_class = {}
    valid_auc = []
    valid_support = []

    for i, class_name in enumerate(target_names):

        binary_true = y_true_bin[:, i]

        # ROC-AUC cannot be calculated if test contains
        # only positive or only negative examples.
        if len(np.unique(binary_true)) < 2:
            roc_auc_per_class[class_name] = None
            continue

        auc_value = roc_auc_score(
            binary_true,
            y_score[:, i]
        )

        roc_auc_per_class[class_name] = float(auc_value)

        valid_auc.append(auc_value)
        valid_support.append(int(binary_true.sum()))

    # Macro average: all classes have equal weight
    roc_auc_macro = (
        float(np.mean(valid_auc)) if valid_auc else None
    )

    # Weighted average: classes weighted by support
    roc_auc_weighted = (
        float(np.average(valid_auc, weights=valid_support))
        if valid_auc else None
    )

    # Micro average: combine all class decisions
    if len(np.unique(y_true_bin.ravel())) == 2:
        roc_auc_micro = float(
            roc_auc_score(
                y_true_bin.ravel(),
                y_score.ravel()
            )
        )
    else:
        roc_auc_micro = None

    # =================================================
    # 6. Evaluation results
    # =================================================

    eval_res = {
        'acc': float(acc),
        'auprc': float(auprc),

        'roc_auc_ovr_macro': roc_auc_macro,
        'roc_auc_ovr_weighted': roc_auc_weighted,
        'roc_auc_ovr_micro': roc_auc_micro,

        'roc_auc_per_class': roc_auc_per_class,

        'confusion_matrix': cm.tolist(),

        'classification_report': report_dict,
        'classification_report_text': report_text,

        'y_pred': np.asarray(y_pred).tolist(),
        'classes': classes.tolist(),
        'target_names': target_names,
    }

    return y_score, eval_res


def plot_classification_results(
    y_true,
    y_pred,
    y_score,
    classes,
    target_names,
    output_dir,
):
    """
    Save confusion matrices and multiclass ROC curves.
    """

    os.makedirs(output_dir, exist_ok=True)

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_score = np.asarray(y_score)
    classes = np.asarray(classes)

    y_true_bin = (
        y_true[:, None] == classes[None, :]
    ).astype(int)

    # =================================================
    # 1. Confusion Matrix: raw counts
    # =================================================

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=classes,
    )

    display_names = [
        name.replace(' ', '\n')
        for name in target_names
    ]

    fig, ax = plt.subplots(figsize=(10, 7))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=display_names,
    )

    disp.plot(
        ax=ax,
        cmap='Blues',
        values_format='d',
        xticks_rotation=90,
        colorbar=False,
    )

    # Размер чисел внутри ячеек
    for text in ax.texts:
        text.set_fontsize(15)
        text.set_fontweight('medium')

    ax.set_title('Confusion Matrix', fontsize=20)

    # Подписи осей
    ax.set_xlabel(
        'Predicted class',
        fontsize=16,
        labelpad=15,
    )
    
    ax.set_ylabel(
        'True class',
        fontsize=16,
        labelpad=15,
    )
    
    # Названия классов
    ax.tick_params(
        axis='both',
        labelsize=13,
    )

    ax.set_aspect('equal', adjustable='box')

    fig.tight_layout()

    fig.savefig(
        os.path.join(output_dir, 'confusion_matrix.png'),
        dpi=200,
    )

    plt.close(fig)

    # Save numerical confusion matrix
    np.savetxt(
        os.path.join(output_dir, 'confusion_matrix.csv'),
        cm,
        delimiter=',',
        fmt='%d',
    )

    # =================================================
    # 2. Normalized Confusion Matrix
    # =================================================

    cm_normalized = confusion_matrix(
        y_true,
        y_pred,
        labels=classes,
        normalize='true',
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm_normalized,
        display_labels=display_names,
    )

    disp.plot(
        ax=ax,
        cmap='Blues',
        values_format='.2f',
        xticks_rotation=90,
        colorbar=False,
    )

    for text in ax.texts:
        text.set_fontsize(15)
        text.set_fontweight('medium')

    ax.set_title('Normalized Confusion Matrix', fontsize=20)

    ax.set_xlabel(
        'Predicted class',
        fontsize=16,
        labelpad=15,
    )
    
    ax.set_ylabel(
        'True class',
        fontsize=16,
        labelpad=15,
    )
    
    ax.tick_params(
        axis='both',
        labelsize=13,
    )

    ax.set_aspect('equal', adjustable='box')
    
    fig.tight_layout()

    fig.savefig(
        os.path.join(output_dir, 'confusion_matrix_normalized.png'),
        dpi=200,
    )

    plt.close(fig)

    np.savetxt(
        os.path.join(output_dir, 'confusion_matrix_normalized.csv'),
        cm_normalized,
        delimiter=',',
        fmt='%.6f',
    )

    # =================================================
    # 3. Multiclass ROC Curves: One-vs-Rest
    # =================================================

    fig, ax = plt.subplots(figsize=(10, 8))

    fpr_list = []
    tpr_list = []

    for i, class_name in enumerate(target_names):

        binary_true = y_true_bin[:, i]

        if len(np.unique(binary_true)) < 2:
            continue

        fpr, tpr, _ = roc_curve(
            binary_true,
            y_score[:, i],
        )

        auc_value = roc_auc_score(
            binary_true,
            y_score[:, i],
        )

        ax.plot(
            fpr,
            tpr,
            label=f'{class_name} (AUC = {auc_value:.3f})',
        )

        fpr_list.append(fpr)
        tpr_list.append(tpr)

    # Micro-average ROC
    if len(np.unique(y_true_bin.ravel())) == 2:

        fpr_micro, tpr_micro, _ = roc_curve(
            y_true_bin.ravel(),
            y_score.ravel(),
        )

        auc_micro = roc_auc_score(
            y_true_bin.ravel(),
            y_score.ravel(),
        )

        ax.plot(
            fpr_micro,
            tpr_micro,
            linestyle=':',
            linewidth=2,
            color='fuchsia',
            label=f'Micro-average curve (AUC = {auc_micro:.3f})',
        )

    # Macro-average ROC curve
    if fpr_list:

        all_fpr = np.unique(
            np.concatenate(fpr_list)
        )

        mean_tpr = np.zeros_like(all_fpr)

        for fpr, tpr in zip(fpr_list, tpr_list):
            mean_tpr += np.interp(all_fpr, fpr, tpr)

        mean_tpr /= len(fpr_list)

        macro_auc_curve = auc(all_fpr, mean_tpr)

        ax.plot(
            all_fpr,
            mean_tpr,
            linestyle='--',
            linewidth=2,
            color='darkturquoise',
            label=f'Macro-average curve (AUC = {macro_auc_curve:.3f})',
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle='--',
        color='gray',
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)

    ax.set_xlabel('False Positive Rate', fontsize=17)
    ax.set_ylabel('True Positive Rate', fontsize=17)

    # Числовые метки осей
    ax.tick_params(
        axis='both',
        labelsize=14,
    )

    ax.set_title('Multiclass ROC Curves', fontsize=20)

    #ax.set_aspect('equal', adjustable='box')

    ax.legend(loc='lower right', fontsize=13)
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        os.path.join(output_dir, 'roc_curve.png'),
        dpi=200,
    )

    plt.close(fig)

    print("\nClassification plots saved to:", output_dir)    
