from pathlib import Path
import json
import sys
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


# ============================================================
# 1. 路径设置
# ============================================================

# The repository root is the parent directory of the ``python`` folder.
PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "baseline_tfidf"
)

MODEL_DIR = (
    PROJECT_DIR
    / "models"
    / "baseline_tfidf"
)

TRAIN_PATH = DATA_DIR / "train.csv.gz"
VALID_PATH = DATA_DIR / "validation.csv.gz"
TEST_PATH = DATA_DIR / "test.csv.gz"


# ============================================================
# 2. 模型参数
# ============================================================

TEXT_COLUMN = "review"
TARGET_COLUMN = "label_high_helpfulness"

# 控制内存占用，同时保留足够多的词语和短语特征
MAX_FEATURES = 100_000

# unigram + bigram
NGRAM_RANGE = (1, 2)

MIN_DF = 5
MAX_DF = 0.98

RANDOM_STATE = 42


# ============================================================
# 3. 创建文件夹
# ============================================================

def create_folders() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# 4. 读取数据
# ============================================================

def load_dataset(
    path: Path,
    split_name: str,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"没有找到 {split_name} 数据：\n{path}"
        )

    df = pd.read_csv(
        path,
        compression="gzip",
        low_memory=False,
    )

    required_columns = [
        "recommendationid",
        "gameid",
        TEXT_COLUMN,
        TARGET_COLUMN,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{split_name} 缺少变量："
            f"{missing_columns}"
        )

    df = df.dropna(
        subset=[
            TEXT_COLUMN,
            TARGET_COLUMN,
        ]
    ).copy()

    df[TEXT_COLUMN] = (
        df[TEXT_COLUMN]
        .astype(str)
        .str.strip()
    )

    df = df[
        df[TEXT_COLUMN].str.len() > 0
    ].copy()

    df[TARGET_COLUMN] = (
        pd.to_numeric(
            df[TARGET_COLUMN],
            errors="raise",
        )
        .astype(int)
    )

    invalid_labels = set(
        df[TARGET_COLUMN].unique()
    ) - {0, 1}

    if invalid_labels:
        raise ValueError(
            f"{split_name} 出现非法标签："
            f"{invalid_labels}"
        )

    return df


def load_all_data() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    print("=" * 76)
    print("读取模型数据")
    print("=" * 76)

    train_df = load_dataset(
        TRAIN_PATH,
        "训练集",
    )

    valid_df = load_dataset(
        VALID_PATH,
        "验证集",
    )

    test_df = load_dataset(
        TEST_PATH,
        "测试集",
    )

    for split_name, subset in [
        ("train", train_df),
        ("validation", valid_df),
        ("test", test_df),
    ]:
        print(
            f"{split_name:<12}"
            f"评论数={len(subset):>8,}，"
            f"游戏数={subset['gameid'].nunique():>4,}，"
            f"正样本率="
            f"{subset[TARGET_COLUMN].mean() * 100:>7.3f}%"
        )

    return train_df, valid_df, test_df


# ============================================================
# 5. TF-IDF
# ============================================================

def build_vectorizer() -> TfidfVectorizer:
    """
    第一版使用词级 TF-IDF。

    strip_accents='unicode':
        对 Unicode 字符进行规范化。

    sublinear_tf=True:
        使用 1 + log(tf)，避免高频词出现次数过多时权重过大。
    """
    return TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        analyzer="word",
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=NGRAM_RANGE,
        min_df=MIN_DF,
        max_df=MAX_DF,
        max_features=MAX_FEATURES,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )


def vectorize_text(
    vectorizer: TfidfVectorizer,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
):
    print("\n" + "=" * 76)
    print("构建 TF-IDF 特征")
    print("=" * 76)

    print("只在训练集上拟合词表和 IDF。")

    x_train = vectorizer.fit_transform(
        train_df[TEXT_COLUMN]
    )

    x_valid = vectorizer.transform(
        valid_df[TEXT_COLUMN]
    )

    x_test = vectorizer.transform(
        test_df[TEXT_COLUMN]
    )

    print(
        f"TF-IDF 特征数量："
        f"{x_train.shape[1]:,}"
    )

    print(
        f"训练矩阵形状："
        f"{x_train.shape}"
    )

    print(
        f"验证矩阵形状："
        f"{x_valid.shape}"
    )

    print(
        f"测试矩阵形状："
        f"{x_test.shape}"
    )

    return x_train, x_valid, x_test


# ============================================================
# 6. 训练逻辑回归
# ============================================================

def train_model(
    x_train,
    y_train: np.ndarray,
) -> LogisticRegression:
    print("\n" + "=" * 76)
    print("训练 Logistic Regression")
    print("=" * 76)

    model = LogisticRegression(
        penalty="l2",
        C=1.0,
        class_weight="balanced",
        solver="saga",
        max_iter=300,
        tol=1e-3,
        random_state=RANDOM_STATE,
        verbose=0,
    )

    with warnings.catch_warnings():
        warnings.simplefilter(
            "always",
            ConvergenceWarning,
        )

        model.fit(
            x_train,
            y_train,
        )

    print(
        f"实际迭代次数："
        f"{int(model.n_iter_[0])}"
    )

    return model


# ============================================================
# 7. 在验证集选择分类阈值
# ============================================================

def select_best_f1_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, pd.DataFrame]:
    """
    使用验证集选择使 F1 最大的概率阈值。

    测试集不能参与阈值选择。
    """
    precision_values, recall_values, thresholds = (
        precision_recall_curve(
            y_true,
            probabilities,
        )
    )

    # precision 和 recall 比 thresholds 多一个元素
    precision_for_thresholds = precision_values[:-1]
    recall_for_thresholds = recall_values[:-1]

    denominator = (
        precision_for_thresholds
        + recall_for_thresholds
    )

    f1_values = np.divide(
        2
        * precision_for_thresholds
        * recall_for_thresholds,
        denominator,
        out=np.zeros_like(
            denominator,
            dtype=float,
        ),
        where=denominator != 0,
    )

    best_index = int(
        np.argmax(f1_values)
    )

    best_threshold = float(
        thresholds[best_index]
    )

    threshold_table = pd.DataFrame(
        {
            "threshold": thresholds,
            "precision": precision_for_thresholds,
            "recall": recall_for_thresholds,
            "f1": f1_values,
        }
    )

    threshold_table = (
        threshold_table
        .sort_values(
            "f1",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    print("\n" + "=" * 76)
    print("验证集阈值选择")
    print("=" * 76)

    print(
        f"使验证集 F1 最大的阈值："
        f"{best_threshold:.6f}"
    )

    print(
        f"对应验证集 F1："
        f"{f1_values[best_index]:.6f}"
    )

    print(
        f"对应 Precision："
        f"{precision_for_thresholds[best_index]:.6f}"
    )

    print(
        f"对应 Recall："
        f"{recall_for_thresholds[best_index]:.6f}"
    )

    return best_threshold, threshold_table


# ============================================================
# 8. 评价指标
# ============================================================

def calculate_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    split_name: str,
) -> tuple[dict, np.ndarray]:
    predictions = (
        probabilities >= threshold
    ).astype(int)

    prevalence = float(
        np.mean(y_true)
    )

    roc_auc = float(
        roc_auc_score(
            y_true,
            probabilities,
        )
    )

    pr_auc = float(
        average_precision_score(
            y_true,
            probabilities,
        )
    )

    pr_auc_lift = (
        pr_auc / prevalence
        if prevalence > 0
        else np.nan
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    metrics = {
        "split": split_name,
        "threshold": threshold,
        "n_reviews": int(len(y_true)),
        "positive_count": int(np.sum(y_true)),
        "prevalence": prevalence,
        "accuracy": float(
            accuracy_score(
                y_true,
                predictions,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                predictions,
            )
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "specificity": float(
            specificity
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "pr_auc_random_baseline": prevalence,
        "pr_auc_lift_over_prevalence": float(
            pr_auc_lift
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }

    return metrics, predictions


def print_metrics(
    metrics: dict,
) -> None:
    print("\n" + "-" * 76)
    print(
        f"{metrics['split']} 结果"
    )
    print("-" * 76)

    print(
        f"样本数："
        f"{metrics['n_reviews']:,}"
    )

    print(
        f"正样本率："
        f"{metrics['prevalence']:.4f}"
    )

    print(
        f"Accuracy："
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Balanced Accuracy："
        f"{metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"Precision："
        f"{metrics['precision']:.4f}"
    )

    print(
        f"Recall："
        f"{metrics['recall']:.4f}"
    )

    print(
        f"F1："
        f"{metrics['f1']:.4f}"
    )

    print(
        f"ROC-AUC："
        f"{metrics['roc_auc']:.4f}"
    )

    print(
        f"PR-AUC："
        f"{metrics['pr_auc']:.4f}"
    )

    print(
        f"随机 PR-AUC 基准："
        f"{metrics['pr_auc_random_baseline']:.4f}"
    )

    print(
        f"PR-AUC Lift："
        f"{metrics['pr_auc_lift_over_prevalence']:.4f}"
    )

    print(
        "\nConfusion Matrix："
    )

    print(
        f"TN={metrics['true_negative']:,}, "
        f"FP={metrics['false_positive']:,}, "
        f"FN={metrics['false_negative']:,}, "
        f"TP={metrics['true_positive']:,}"
    )


# ============================================================
# 9. 关键词解释
# ============================================================

def extract_top_features(
    vectorizer: TfidfVectorizer,
    model: LogisticRegression,
    top_n: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    正系数：
        更倾向预测为高帮助度评论。

    负系数：
        更倾向预测为普通评论。

    注意：
        系数代表模型中的统计关联，
        不等于因果影响。
    """
    feature_names = (
        vectorizer.get_feature_names_out()
    )

    coefficients = (
        model.coef_[0]
    )

    positive_indices = np.argsort(
        coefficients
    )[-top_n:][::-1]

    negative_indices = np.argsort(
        coefficients
    )[:top_n]

    positive_features = pd.DataFrame(
        {
            "feature": feature_names[
                positive_indices
            ],
            "coefficient": coefficients[
                positive_indices
            ],
            "direction": (
                "associated_with_high_helpfulness"
            ),
        }
    )

    negative_features = pd.DataFrame(
        {
            "feature": feature_names[
                negative_indices
            ],
            "coefficient": coefficients[
                negative_indices
            ],
            "direction": (
                "associated_with_low_helpfulness"
            ),
        }
    )

    return (
        positive_features,
        negative_features,
    )


# ============================================================
# 10. 保存预测结果
# ============================================================

def build_prediction_output(
    df: pd.DataFrame,
    probabilities: np.ndarray,
    predictions: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    output = df[
        [
            "recommendationid",
            "gameid",
            TARGET_COLUMN,
        ]
    ].copy()

    output["predicted_probability"] = (
        probabilities
    )

    output["classification_threshold"] = (
        threshold
    )

    output["predicted_label"] = (
        predictions
    )

    output["prediction_correct"] = (
        output["predicted_label"]
        == output[TARGET_COLUMN]
    ).astype(int)

    return output


# ============================================================
# 11. 绘制 ROC 和 PR 曲线
# ============================================================

def save_roc_curve(
    validation_y: np.ndarray,
    validation_probabilities: np.ndarray,
    test_y: np.ndarray,
    test_probabilities: np.ndarray,
) -> None:
    valid_fpr, valid_tpr, _ = roc_curve(
        validation_y,
        validation_probabilities,
    )

    test_fpr, test_tpr, _ = roc_curve(
        test_y,
        test_probabilities,
    )

    valid_auc = roc_auc_score(
        validation_y,
        validation_probabilities,
    )

    test_auc = roc_auc_score(
        test_y,
        test_probabilities,
    )

    plt.figure(
        figsize=(8, 6)
    )

    plt.plot(
        valid_fpr,
        valid_tpr,
        label=(
            f"Validation "
            f"(AUC={valid_auc:.3f})"
        ),
    )

    plt.plot(
        test_fpr,
        test_tpr,
        label=(
            f"Test "
            f"(AUC={test_auc:.3f})"
        ),
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random",
    )

    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.title(
        "TF-IDF Logistic Regression ROC Curve"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "roc_curve.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()


def save_pr_curve(
    validation_y: np.ndarray,
    validation_probabilities: np.ndarray,
    test_y: np.ndarray,
    test_probabilities: np.ndarray,
) -> None:
    valid_precision, valid_recall, _ = (
        precision_recall_curve(
            validation_y,
            validation_probabilities,
        )
    )

    test_precision, test_recall, _ = (
        precision_recall_curve(
            test_y,
            test_probabilities,
        )
    )

    valid_ap = average_precision_score(
        validation_y,
        validation_probabilities,
    )

    test_ap = average_precision_score(
        test_y,
        test_probabilities,
    )

    plt.figure(
        figsize=(8, 6)
    )

    plt.plot(
        valid_recall,
        valid_precision,
        label=(
            f"Validation "
            f"(AP={valid_ap:.3f})"
        ),
    )

    plt.plot(
        test_recall,
        test_precision,
        label=(
            f"Test "
            f"(AP={test_ap:.3f})"
        ),
    )

    plt.axhline(
        y=float(np.mean(validation_y)),
        linestyle="--",
        label=(
            "Validation prevalence"
        ),
    )

    plt.axhline(
        y=float(np.mean(test_y)),
        linestyle=":",
        label=(
            "Test prevalence"
        ),
    )

    plt.xlabel(
        "Recall"
    )

    plt.ylabel(
        "Precision"
    )

    plt.title(
        "TF-IDF Logistic Regression Precision-Recall Curve"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "precision_recall_curve.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 12. 保存参数
# ============================================================

def save_model_configuration(
    best_threshold: float,
) -> None:
    configuration = {
        "project": (
            "Steam Review Helpfulness Prediction"
        ),
        "model": (
            "TF-IDF + Logistic Regression"
        ),
        "text_column": TEXT_COLUMN,
        "target_column": TARGET_COLUMN,
        "tfidf_max_features": MAX_FEATURES,
        "tfidf_ngram_range": list(
            NGRAM_RANGE
        ),
        "tfidf_min_df": MIN_DF,
        "tfidf_max_df": MAX_DF,
        "logistic_regression_C": 1.0,
        "class_weight": "balanced",
        "solver": "saga",
        "selected_validation_threshold": (
            best_threshold
        ),
        "random_state": RANDOM_STATE,
    }

    with open(
        OUTPUT_DIR
        / "model_configuration.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            configuration,
            file,
            ensure_ascii=False,
            indent=2,
        )


# ============================================================
# 13. 主程序
# ============================================================

def main() -> None:
    create_folders()

    (
        train_df,
        valid_df,
        test_df,
    ) = load_all_data()

    y_train = (
        train_df[TARGET_COLUMN]
        .to_numpy()
    )

    y_valid = (
        valid_df[TARGET_COLUMN]
        .to_numpy()
    )

    y_test = (
        test_df[TARGET_COLUMN]
        .to_numpy()
    )

    vectorizer = build_vectorizer()

    (
        x_train,
        x_valid,
        x_test,
    ) = vectorize_text(
        vectorizer=vectorizer,
        train_df=train_df,
        valid_df=valid_df,
        test_df=test_df,
    )

    model = train_model(
        x_train=x_train,
        y_train=y_train,
    )

    validation_probabilities = (
        model.predict_proba(
            x_valid
        )[:, 1]
    )

    test_probabilities = (
        model.predict_proba(
            x_test
        )[:, 1]
    )

    (
        best_threshold,
        threshold_table,
    ) = select_best_f1_threshold(
        y_true=y_valid,
        probabilities=validation_probabilities,
    )

    validation_metrics, validation_predictions = (
        calculate_metrics(
            y_true=y_valid,
            probabilities=validation_probabilities,
            threshold=best_threshold,
            split_name="validation",
        )
    )

    test_metrics, test_predictions = (
        calculate_metrics(
            y_true=y_test,
            probabilities=test_probabilities,
            threshold=best_threshold,
            split_name="test",
        )
    )

    print_metrics(
        validation_metrics
    )

    print_metrics(
        test_metrics
    )

    print("\n" + "=" * 76)
    print("测试集分类报告")
    print("=" * 76)

    test_report_text = classification_report(
        y_test,
        test_predictions,
        digits=4,
        zero_division=0,
    )

    print(
        test_report_text
    )

    # --------------------------------------------------------
    # 保存模型和向量器
    # --------------------------------------------------------

    joblib.dump(
        vectorizer,
        MODEL_DIR
        / "tfidf_vectorizer.joblib",
    )

    joblib.dump(
        model,
        MODEL_DIR
        / "logistic_regression.joblib",
    )

    # --------------------------------------------------------
    # 保存评价结果
    # --------------------------------------------------------

    metrics_df = pd.DataFrame(
        [
            validation_metrics,
            test_metrics,
        ]
    )

    metrics_df.to_csv(
        OUTPUT_DIR / "metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    threshold_table.head(
        5000
    ).to_csv(
        OUTPUT_DIR
        / "validation_threshold_search.csv",
        index=False,
        encoding="utf-8-sig",
    )

    (
        positive_features,
        negative_features,
    ) = extract_top_features(
        vectorizer=vectorizer,
        model=model,
        top_n=100,
    )

    positive_features.to_csv(
        OUTPUT_DIR
        / "top_positive_features.csv",
        index=False,
        encoding="utf-8-sig",
    )

    negative_features.to_csv(
        OUTPUT_DIR
        / "top_negative_features.csv",
        index=False,
        encoding="utf-8-sig",
    )

    validation_output = (
        build_prediction_output(
            df=valid_df,
            probabilities=(
                validation_probabilities
            ),
            predictions=(
                validation_predictions
            ),
            threshold=best_threshold,
        )
    )

    test_output = (
        build_prediction_output(
            df=test_df,
            probabilities=(
                test_probabilities
            ),
            predictions=(
                test_predictions
            ),
            threshold=best_threshold,
        )
    )

    validation_output.to_csv(
        OUTPUT_DIR
        / "validation_predictions.csv.gz",
        index=False,
        compression="gzip",
        encoding="utf-8",
    )

    test_output.to_csv(
        OUTPUT_DIR
        / "test_predictions.csv.gz",
        index=False,
        compression="gzip",
        encoding="utf-8",
    )

    with open(
        OUTPUT_DIR
        / "test_classification_report.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(
            test_report_text
        )

    save_roc_curve(
        validation_y=y_valid,
        validation_probabilities=(
            validation_probabilities
        ),
        test_y=y_test,
        test_probabilities=(
            test_probabilities
        ),
    )

    save_pr_curve(
        validation_y=y_valid,
        validation_probabilities=(
            validation_probabilities
        ),
        test_y=y_test,
        test_probabilities=(
            test_probabilities
        ),
    )

    save_model_configuration(
        best_threshold=best_threshold
    )

    print("\n" + "=" * 76)
    print("TF-IDF Baseline 完成")
    print("=" * 76)

    print("\n结果文件夹：")
    print(OUTPUT_DIR)

    print("\n模型文件夹：")
    print(MODEL_DIR)

    print("\n重点查看：")
    print(
        OUTPUT_DIR
        / "metrics.csv"
    )
    print(
        OUTPUT_DIR
        / "top_positive_features.csv"
    )
    print(
        OUTPUT_DIR
        / "top_negative_features.csv"
    )
    print(
        OUTPUT_DIR
        / "precision_recall_curve.png"
    )
    print(
        OUTPUT_DIR
        / "roc_curve.png"
    )


if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print("\n程序运行失败：")
        print(
            repr(error)
        )
        sys.exit(1)