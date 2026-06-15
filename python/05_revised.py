from pathlib import Path
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, hstack

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


# ============================================================
# 1. 路径
# ============================================================

# The repository root is the parent directory of the ``python`` folder.
PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
)

BASELINE_OUTPUT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "baseline_tfidf"
)

BASELINE_MODEL_DIR = (
    PROJECT_DIR
    / "models"
    / "baseline_tfidf"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "tfidf_metadata"
)

MODEL_DIR = (
    PROJECT_DIR
    / "models"
    / "tfidf_metadata"
)

TRAIN_PATH = DATA_DIR / "train.csv.gz"
VALID_PATH = DATA_DIR / "validation.csv.gz"
TEST_PATH = DATA_DIR / "test.csv.gz"

VECTORIZER_PATH = (
    BASELINE_MODEL_DIR
    / "tfidf_vectorizer.joblib"
)

BASELINE_METRICS_PATH = (
    BASELINE_OUTPUT_DIR
    / "metrics.csv"
)

TEXT_COLUMN = "review"
TARGET_COLUMN = "label_high_helpfulness"

RANDOM_STATE = 42

# 融合模型的最大迭代次数
COMBINED_MAX_ITER = 1500

# 收敛判断容差
COMBINED_TOLERANCE = 1e-3


# ============================================================
# 2. 元数据特征
# ============================================================

RAW_NUMERIC_COLUMNS = [
    "voted_up",
    "review_char_count",
    "review_word_count",
    "review_sentence_count",
    "exclamation_count",
    "question_count",
    "digit_count",
    "uppercase_ratio",
    "digit_ratio",
    "average_word_length",
]

FINAL_NUMERIC_FEATURES = [
    "voted_up",
    "log_review_char_count",
    "log_review_word_count",
    "log_review_sentence_count",
    "log_exclamation_count",
    "log_question_count",
    "log_digit_count",
    "uppercase_ratio",
    "digit_ratio",
    "average_word_length",
]


# ============================================================
# 3. 创建输出文件夹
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
    """
    读取训练集、验证集或测试集，并检查必要变量。
    """
    if not path.exists():
        raise FileNotFoundError(
            f"没有找到 {split_name}：\n{path}"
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
    ] + RAW_NUMERIC_COLUMNS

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

    invalid_labels = (
        set(df[TARGET_COLUMN].unique())
        - {0, 1}
    )

    if invalid_labels:
        raise ValueError(
            f"{split_name} 存在非法标签："
            f"{invalid_labels}"
        )

    return df


# ============================================================
# 5. 构造 Metadata 特征
# ============================================================

def build_numeric_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    构造用于模型训练的数值和结构特征。

    对计数类变量使用 log1p，
    减少极端长评论带来的影响。
    """
    features = pd.DataFrame(
        index=df.index
    )

    features["voted_up"] = pd.to_numeric(
        df["voted_up"],
        errors="coerce",
    )

    log_columns = {
        "review_char_count":
            "log_review_char_count",

        "review_word_count":
            "log_review_word_count",

        "review_sentence_count":
            "log_review_sentence_count",

        "exclamation_count":
            "log_exclamation_count",

        "question_count":
            "log_question_count",

        "digit_count":
            "log_digit_count",
    }

    for source_column, target_column in log_columns.items():
        values = pd.to_numeric(
            df[source_column],
            errors="coerce",
        ).clip(lower=0)

        features[target_column] = np.log1p(
            values
        )

    features["uppercase_ratio"] = pd.to_numeric(
        df["uppercase_ratio"],
        errors="coerce",
    )

    features["digit_ratio"] = pd.to_numeric(
        df["digit_ratio"],
        errors="coerce",
    )

    features["average_word_length"] = pd.to_numeric(
        df["average_word_length"],
        errors="coerce",
    )

    features = features.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    features = features.fillna(
        0.0
    )

    return features[
        FINAL_NUMERIC_FEATURES
    ]


def scale_numeric_features(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
):
    """
    只在训练集上拟合 StandardScaler，
    再转换验证集和测试集。
    """
    train_numeric = build_numeric_features(
        train_df
    )

    valid_numeric = build_numeric_features(
        valid_df
    )

    test_numeric = build_numeric_features(
        test_df
    )

    scaler = StandardScaler()

    x_train_numeric = scaler.fit_transform(
        train_numeric
    )

    x_valid_numeric = scaler.transform(
        valid_numeric
    )

    x_test_numeric = scaler.transform(
        test_numeric
    )

    return (
        csr_matrix(x_train_numeric),
        csr_matrix(x_valid_numeric),
        csr_matrix(x_test_numeric),
        scaler,
    )


# ============================================================
# 6. 使用验证集选择分类阈值
# ============================================================

def select_best_f1_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, float, float, float]:
    """
    在验证集上选择使 F1 最大的概率阈值。

    返回：
    1. 最佳阈值
    2. 最佳 F1
    3. 对应 Precision
    4. 对应 Recall
    """
    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            probabilities,
        )
    )

    # precision 和 recall 比 thresholds 多一个元素
    precision_for_thresholds = precision[:-1]
    recall_for_thresholds = recall[:-1]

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

    best_f1 = float(
        f1_values[best_index]
    )

    best_precision = float(
        precision_for_thresholds[best_index]
    )

    best_recall = float(
        recall_for_thresholds[best_index]
    )

    return (
        best_threshold,
        best_f1,
        best_precision,
        best_recall,
    )


# ============================================================
# 7. 计算评价指标
# ============================================================

def calculate_metrics(
    model_name: str,
    split_name: str,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:
    predictions = (
        probabilities >= threshold
    ).astype(int)

    prevalence = float(
        y_true.mean()
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    pr_auc = float(
        average_precision_score(
            y_true,
            probabilities,
        )
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    return {
        "model": model_name,
        "split": split_name,
        "threshold": threshold,
        "n_reviews": int(len(y_true)),
        "positive_count": int(y_true.sum()),
        "negative_count": int(
            len(y_true) - y_true.sum()
        ),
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

        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities,
            )
        ),

        "pr_auc": pr_auc,

        "pr_auc_random_baseline": prevalence,

        "pr_auc_lift_over_prevalence": (
            pr_auc / prevalence
            if prevalence > 0
            else np.nan
        ),

        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def evaluate_model(
    model_name: str,
    model,
    x_valid,
    y_valid: np.ndarray,
    x_test,
    y_test: np.ndarray,
) -> tuple[list[dict], float]:
    """
    使用验证集选择阈值，再把相同阈值应用到测试集。
    """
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
        threshold,
        validation_best_f1,
        validation_best_precision,
        validation_best_recall,
    ) = select_best_f1_threshold(
        y_true=y_valid,
        probabilities=validation_probabilities,
    )

    print(
        f"\n{model_name} 验证集阈值选择："
    )

    print(
        f"最佳阈值："
        f"{threshold:.6f}"
    )

    print(
        f"验证集最佳 F1："
        f"{validation_best_f1:.6f}"
    )

    print(
        f"验证集对应 Precision："
        f"{validation_best_precision:.6f}"
    )

    print(
        f"验证集对应 Recall："
        f"{validation_best_recall:.6f}"
    )

    validation_metrics = calculate_metrics(
        model_name=model_name,
        split_name="validation",
        y_true=y_valid,
        probabilities=validation_probabilities,
        threshold=threshold,
    )

    test_metrics = calculate_metrics(
        model_name=model_name,
        split_name="test",
        y_true=y_test,
        probabilities=test_probabilities,
        threshold=threshold,
    )

    return [
        validation_metrics,
        test_metrics,
    ], threshold


# ============================================================
# 8. 打印结果
# ============================================================

def print_result(
    metrics: dict,
) -> None:
    print("\n" + "-" * 76)

    print(
        f"{metrics['model']} - "
        f"{metrics['split']}"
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
        f"Threshold："
        f"{metrics['threshold']:.6f}"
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
        f"Specificity："
        f"{metrics['specificity']:.4f}"
    )

    print(
        f"F1："
        f"{metrics['f1']:.4f}"
    )

    print(
        f"TN={metrics['true_negative']:,}, "
        f"FP={metrics['false_positive']:,}, "
        f"FN={metrics['false_negative']:,}, "
        f"TP={metrics['true_positive']:,}"
    )


# ============================================================
# 9. 检查模型是否收敛
# ============================================================

def check_convergence(
    model: LogisticRegression,
    maximum_iterations: int,
    model_name: str,
) -> bool:
    actual_iterations = int(
        model.n_iter_[0]
    )

    print(
        f"\n{model_name} 实际迭代次数："
        f"{actual_iterations}"
    )

    if actual_iterations >= maximum_iterations:
        print(
            f"警告：{model_name} 已达到最大迭代次数 "
            f"{maximum_iterations}，可能仍未完全收敛。"
        )

        print(
            "如果同时出现 ConvergenceWarning，"
            "下一步可以把 tol 从 1e-3 调整为 3e-3。"
        )

        return False

    print(
        f"{model_name} 已在达到最大迭代次数前停止，"
        "可视为已经满足当前收敛条件。"
    )

    return True


# ============================================================
# 10. 保存 Metadata 系数
# ============================================================

def create_metadata_coefficient_table(
    scaler: StandardScaler,
    metadata_model: LogisticRegression,
    combined_model: LogisticRegression,
) -> pd.DataFrame:
    """
    保存 Metadata-only 模型和融合模型中的数值特征系数。

    所有数值变量都经过标准化，因此不同变量的系数
    在一定程度上可以进行绝对值比较。
    """
    coefficient_table = pd.DataFrame(
        {
            "feature": FINAL_NUMERIC_FEATURES,

            "training_mean": scaler.mean_,

            "training_standard_deviation":
                scaler.scale_,

            "metadata_only_coefficient":
                metadata_model.coef_[0],

            "combined_model_coefficient":
                combined_model.coef_[0][
                    -len(FINAL_NUMERIC_FEATURES):
                ],
        }
    )

    coefficient_table[
        "absolute_metadata_only_coefficient"
    ] = (
        coefficient_table[
            "metadata_only_coefficient"
        ].abs()
    )

    coefficient_table[
        "absolute_combined_coefficient"
    ] = (
        coefficient_table[
            "combined_model_coefficient"
        ].abs()
    )

    coefficient_table = (
        coefficient_table
        .sort_values(
            "absolute_combined_coefficient",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    return coefficient_table


# ============================================================
# 11. 主程序
# ============================================================

def main() -> None:
    create_folders()

    print("=" * 76)
    print("读取数据")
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

    print(
        f"train："
        f"{len(train_df):,} 条评论，"
        f"{train_df['gameid'].nunique():,} 个游戏，"
        f"正样本率 "
        f"{train_df[TARGET_COLUMN].mean() * 100:.3f}%"
    )

    print(
        f"validation："
        f"{len(valid_df):,} 条评论，"
        f"{valid_df['gameid'].nunique():,} 个游戏，"
        f"正样本率 "
        f"{valid_df[TARGET_COLUMN].mean() * 100:.3f}%"
    )

    print(
        f"test："
        f"{len(test_df):,} 条评论，"
        f"{test_df['gameid'].nunique():,} 个游戏，"
        f"正样本率 "
        f"{test_df[TARGET_COLUMN].mean() * 100:.3f}%"
    )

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

    # --------------------------------------------------------
    # 处理 Metadata 特征
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("处理 Metadata 特征")
    print("=" * 76)

    (
        x_train_numeric,
        x_valid_numeric,
        x_test_numeric,
        scaler,
    ) = scale_numeric_features(
        train_df=train_df,
        valid_df=valid_df,
        test_df=test_df,
    )

    print(
        f"Metadata 特征数："
        f"{x_train_numeric.shape[1]}"
    )

    print(
        f"训练集 Metadata 矩阵："
        f"{x_train_numeric.shape}"
    )

    # --------------------------------------------------------
    # Metadata-only 模型
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("训练 Metadata-only Logistic Regression")
    print("=" * 76)

    metadata_model = LogisticRegression(
        penalty="l2",
        C=1.0,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=1000,
        tol=1e-4,
        random_state=RANDOM_STATE,
    )

    metadata_model.fit(
        x_train_numeric,
        y_train,
    )

    metadata_converged = check_convergence(
        model=metadata_model,
        maximum_iterations=1000,
        model_name=(
            "Metadata-only Logistic Regression"
        ),
    )

    (
        metadata_metrics,
        metadata_threshold,
    ) = evaluate_model(
        model_name=(
            "Metadata-only Logistic Regression"
        ),
        model=metadata_model,
        x_valid=x_valid_numeric,
        y_valid=y_valid,
        x_test=x_test_numeric,
        y_test=y_test,
    )

    # --------------------------------------------------------
    # 加载 TF-IDF 向量器
    # --------------------------------------------------------

    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            f"没有找到 TF-IDF 向量器：\n"
            f"{VECTORIZER_PATH}\n"
            "请先确认 04.py 已成功运行。"
        )

    print("\n" + "=" * 76)
    print("加载并转换 TF-IDF 特征")
    print("=" * 76)

    vectorizer = joblib.load(
        VECTORIZER_PATH
    )

    x_train_text = vectorizer.transform(
        train_df[TEXT_COLUMN]
    )

    x_valid_text = vectorizer.transform(
        valid_df[TEXT_COLUMN]
    )

    x_test_text = vectorizer.transform(
        test_df[TEXT_COLUMN]
    )

    print(
        f"TF-IDF 特征数："
        f"{x_train_text.shape[1]:,}"
    )

    print(
        f"训练集 TF-IDF 矩阵："
        f"{x_train_text.shape}"
    )

    # --------------------------------------------------------
    # 融合文本与 Metadata
    # --------------------------------------------------------

    x_train_combined = hstack(
        [
            x_train_text,
            x_train_numeric,
        ],
        format="csr",
    )

    x_valid_combined = hstack(
        [
            x_valid_text,
            x_valid_numeric,
        ],
        format="csr",
    )

    x_test_combined = hstack(
        [
            x_test_text,
            x_test_numeric,
        ],
        format="csr",
    )

    print(
        f"融合后特征数："
        f"{x_train_combined.shape[1]:,}"
    )

    print(
        f"训练集融合矩阵："
        f"{x_train_combined.shape}"
    )

    # --------------------------------------------------------
    # TF-IDF + Metadata 模型
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("训练 TF-IDF + Metadata Logistic Regression")
    print("=" * 76)

    print(
        f"最大迭代次数："
        f"{COMBINED_MAX_ITER}"
    )

    print(
        f"收敛容差："
        f"{COMBINED_TOLERANCE}"
    )

    combined_model = LogisticRegression(
        penalty="l2",
        C=1.0,
        class_weight="balanced",
        solver="saga",
        max_iter=COMBINED_MAX_ITER,
        tol=COMBINED_TOLERANCE,
        random_state=RANDOM_STATE,

        # 显示迭代过程
        verbose=1,

        # 使用所有可用 CPU 核心
        n_jobs=-1,
    )

    convergence_warning_occurred = False

    with warnings.catch_warnings(
        record=True
    ) as caught_warnings:
        warnings.simplefilter(
            "always",
            ConvergenceWarning,
        )

        combined_model.fit(
            x_train_combined,
            y_train,
        )

        for warning_item in caught_warnings:
            if issubclass(
                warning_item.category,
                ConvergenceWarning,
            ):
                convergence_warning_occurred = True

                print(
                    "\n检测到 ConvergenceWarning："
                )

                print(
                    str(warning_item.message)
                )

    combined_converged_by_iterations = (
        check_convergence(
            model=combined_model,
            maximum_iterations=COMBINED_MAX_ITER,
            model_name=(
                "TF-IDF + Metadata Logistic Regression"
            ),
        )
    )

    combined_converged = (
        combined_converged_by_iterations
        and not convergence_warning_occurred
    )

    if combined_converged:
        print(
            "\n融合模型收敛状态：已收敛"
        )
    else:
        print(
            "\n融合模型收敛状态：可能未完全收敛"
        )

    (
        combined_metrics,
        combined_threshold,
    ) = evaluate_model(
        model_name=(
            "TF-IDF + Metadata Logistic Regression"
        ),
        model=combined_model,
        x_valid=x_valid_combined,
        y_valid=y_valid,
        x_test=x_test_combined,
        y_test=y_test,
    )

    # --------------------------------------------------------
    # 打印结果
    # --------------------------------------------------------

    all_new_metrics = (
        metadata_metrics
        + combined_metrics
    )

    print("\n" + "=" * 76)
    print("模型评价结果")
    print("=" * 76)

    for result in all_new_metrics:
        print_result(
            result
        )

    new_metrics_df = pd.DataFrame(
        all_new_metrics
    )

    new_metrics_df[
        "model_converged"
    ] = new_metrics_df[
        "model"
    ].map(
        {
            "Metadata-only Logistic Regression":
                metadata_converged,

            "TF-IDF + Metadata Logistic Regression":
                combined_converged,
        }
    )

    # --------------------------------------------------------
    # 读取原 TF-IDF baseline 结果
    # --------------------------------------------------------

    comparison_parts = []

    if BASELINE_METRICS_PATH.exists():
        baseline_metrics = pd.read_csv(
            BASELINE_METRICS_PATH
        )

        if "model" not in baseline_metrics.columns:
            baseline_metrics.insert(
                0,
                "model",
                "TF-IDF Logistic Regression",
            )
        else:
            baseline_metrics["model"] = (
                "TF-IDF Logistic Regression"
            )

        baseline_metrics[
            "model_converged"
        ] = True

        comparison_parts.append(
            baseline_metrics
        )

    else:
        print(
            "\n提示：没有找到原 TF-IDF baseline 的 "
            "metrics.csv。"
        )

        print(
            f"预期路径："
            f"{BASELINE_METRICS_PATH}"
        )

    comparison_parts.append(
        new_metrics_df
    )

    comparison_df = pd.concat(
        comparison_parts,
        ignore_index=True,
        sort=False,
    )

    comparison_path = (
        OUTPUT_DIR
        / "model_comparison_metrics.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 计算相对于 TF-IDF baseline 的提升
    # --------------------------------------------------------

    test_comparison = comparison_df[
        comparison_df["split"] == "test"
    ].copy()

    baseline_test_rows = test_comparison[
        test_comparison["model"]
        == "TF-IDF Logistic Regression"
    ]

    improvement_rows = []

    if len(baseline_test_rows) == 1:
        baseline_test = (
            baseline_test_rows.iloc[0]
        )

        baseline_pr_auc = float(
            baseline_test["pr_auc"]
        )

        baseline_roc_auc = float(
            baseline_test["roc_auc"]
        )

        baseline_f1 = float(
            baseline_test["f1"]
        )

        for _, row in test_comparison.iterrows():
            current_pr_auc = float(
                row["pr_auc"]
            )

            current_roc_auc = float(
                row["roc_auc"]
            )

            current_f1 = float(
                row["f1"]
            )

            improvement_rows.append(
                {
                    "model": row["model"],

                    "test_pr_auc":
                        current_pr_auc,

                    "pr_auc_absolute_improvement":
                        (
                            current_pr_auc
                            - baseline_pr_auc
                        ),

                    "pr_auc_relative_improvement_pct":
                        (
                            (
                                current_pr_auc
                                - baseline_pr_auc
                            )
                            / baseline_pr_auc
                            * 100
                        ),

                    "test_roc_auc":
                        current_roc_auc,

                    "roc_auc_absolute_improvement":
                        (
                            current_roc_auc
                            - baseline_roc_auc
                        ),

                    "test_f1":
                        current_f1,

                    "f1_absolute_improvement":
                        (
                            current_f1
                            - baseline_f1
                        ),

                    "f1_relative_improvement_pct":
                        (
                            (
                                current_f1
                                - baseline_f1
                            )
                            / baseline_f1
                            * 100
                        ),
                }
            )

    if improvement_rows:
        improvement_df = pd.DataFrame(
            improvement_rows
        )

        improvement_df.to_csv(
            OUTPUT_DIR
            / "test_improvement_over_tfidf.csv",
            index=False,
            encoding="utf-8-sig",
        )

    # --------------------------------------------------------
    # 保存 Metadata 系数
    # --------------------------------------------------------

    metadata_coefficients = (
        create_metadata_coefficient_table(
            scaler=scaler,
            metadata_model=metadata_model,
            combined_model=combined_model,
        )
    )

    metadata_coefficients_path = (
        OUTPUT_DIR
        / "metadata_coefficients.csv"
    )

    metadata_coefficients.to_csv(
        metadata_coefficients_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 保存模型与预处理器
    # --------------------------------------------------------

    joblib.dump(
        scaler,
        MODEL_DIR
        / "metadata_scaler.joblib",
    )

    joblib.dump(
        metadata_model,
        MODEL_DIR
        / "metadata_only_logistic.joblib",
    )

    joblib.dump(
        combined_model,
        MODEL_DIR
        / "tfidf_metadata_logistic.joblib",
    )

    # --------------------------------------------------------
    # 保存阈值和模型状态
    # --------------------------------------------------------

    threshold_summary = pd.DataFrame(
        {
            "model": [
                "Metadata-only Logistic Regression",
                "TF-IDF + Metadata Logistic Regression",
            ],

            "validation_selected_threshold": [
                metadata_threshold,
                combined_threshold,
            ],

            "maximum_iterations": [
                1000,
                COMBINED_MAX_ITER,
            ],

            "actual_iterations": [
                int(metadata_model.n_iter_[0]),
                int(combined_model.n_iter_[0]),
            ],

            "tolerance": [
                1e-4,
                COMBINED_TOLERANCE,
            ],

            "convergence_warning_occurred": [
                False,
                convergence_warning_occurred,
            ],

            "model_converged": [
                metadata_converged,
                combined_converged,
            ],
        }
    )

    threshold_summary_path = (
        OUTPUT_DIR
        / "selected_thresholds_and_convergence.csv"
    )

    threshold_summary.to_csv(
        threshold_summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 完成
    # --------------------------------------------------------

    print("\n" + "=" * 76)
    print("实验完成")
    print("=" * 76)

    print("\n重点查看：")

    print(
        comparison_path
    )

    print(
        metadata_coefficients_path
    )

    print(
        threshold_summary_path
    )

    improvement_path = (
        OUTPUT_DIR
        / "test_improvement_over_tfidf.csv"
    )

    if improvement_path.exists():
        print(
            improvement_path
        )

    print("\n保存的模型：")

    print(
        MODEL_DIR
        / "metadata_only_logistic.joblib"
    )

    print(
        MODEL_DIR
        / "tfidf_metadata_logistic.joblib"
    )

    print(
        MODEL_DIR
        / "metadata_scaler.joblib"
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