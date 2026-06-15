from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

OUTPUT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "ablation_study"
)

MODEL_DIR = (
    PROJECT_DIR
    / "models"
    / "ablation_study"
)

TFIDF_METRICS_PATH = (
    PROJECT_DIR
    / "outputs"
    / "baseline_tfidf"
    / "metrics.csv"
)

COMBINED_METRICS_PATH = (
    PROJECT_DIR
    / "outputs"
    / "tfidf_metadata"
    / "model_comparison_metrics.csv"
)

TRAIN_PATH = DATA_DIR / "train.csv.gz"
VALID_PATH = DATA_DIR / "validation.csv.gz"
TEST_PATH = DATA_DIR / "test.csv.gz"

TARGET_COLUMN = "label_high_helpfulness"
RANDOM_STATE = 42


# ============================================================
# 2. 消融实验特征组合
# ============================================================

FEATURE_GROUPS = {
    "Voted-up only": [
        "voted_up",
    ],

    "Character count only": [
        "log_review_char_count",
    ],

    "Word count only": [
        "log_review_word_count",
    ],

    "Length features": [
        "log_review_char_count",
        "log_review_word_count",
        "log_review_sentence_count",
        "average_word_length",
    ],

    "Style features": [
        "log_exclamation_count",
        "log_question_count",
        "log_digit_count",
        "uppercase_ratio",
        "digit_ratio",
    ],

    "Length + voted-up": [
        "voted_up",
        "log_review_char_count",
        "log_review_word_count",
        "log_review_sentence_count",
        "average_word_length",
    ],

    "All metadata": [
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
    ],
}


# ============================================================
# 3. 文件夹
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
            f"没有找到 {split_name}：\n{path}"
        )

    df = pd.read_csv(
        path,
        compression="gzip",
        low_memory=False,
    )

    required_columns = [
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

    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="raise",
    ).astype(int)

    return df


# ============================================================
# 5. 构造 Metadata
# ============================================================

def build_all_metadata(
    df: pd.DataFrame,
) -> pd.DataFrame:
    features = pd.DataFrame(
        index=df.index
    )

    features["voted_up"] = pd.to_numeric(
        df["voted_up"],
        errors="coerce",
    )

    features["log_review_char_count"] = np.log1p(
        pd.to_numeric(
            df["review_char_count"],
            errors="coerce",
        ).clip(lower=0)
    )

    features["log_review_word_count"] = np.log1p(
        pd.to_numeric(
            df["review_word_count"],
            errors="coerce",
        ).clip(lower=0)
    )

    features["log_review_sentence_count"] = np.log1p(
        pd.to_numeric(
            df["review_sentence_count"],
            errors="coerce",
        ).clip(lower=0)
    )

    features["log_exclamation_count"] = np.log1p(
        pd.to_numeric(
            df["exclamation_count"],
            errors="coerce",
        ).clip(lower=0)
    )

    features["log_question_count"] = np.log1p(
        pd.to_numeric(
            df["question_count"],
            errors="coerce",
        ).clip(lower=0)
    )

    features["log_digit_count"] = np.log1p(
        pd.to_numeric(
            df["digit_count"],
            errors="coerce",
        ).clip(lower=0)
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

    return features


# ============================================================
# 6. 验证集选择最佳 F1 阈值
# ============================================================

def select_best_f1_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            probabilities,
        )
    )

    precision = precision[:-1]
    recall = recall[:-1]

    denominator = precision + recall

    f1_values = np.divide(
        2 * precision * recall,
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

    return float(
        thresholds[best_index]
    )


# ============================================================
# 7. 指标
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

    return {
        "model": model_name,
        "split": split_name,
        "threshold": threshold,
        "n_reviews": int(len(y_true)),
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


# ============================================================
# 8. 训练单组消融模型
# ============================================================

def run_single_ablation(
    model_name: str,
    feature_names: list[str],
    train_features: pd.DataFrame,
    valid_features: pd.DataFrame,
    test_features: pd.DataFrame,
    y_train: np.ndarray,
    y_valid: np.ndarray,
    y_test: np.ndarray,
) -> tuple[list[dict], LogisticRegression, StandardScaler]:
    print("\n" + "=" * 76)
    print(f"训练：{model_name}")
    print("=" * 76)

    print(
        "使用特征："
        + ", ".join(feature_names)
    )

    scaler = StandardScaler()

    x_train = scaler.fit_transform(
        train_features[
            feature_names
        ]
    )

    x_valid = scaler.transform(
        valid_features[
            feature_names
        ]
    )

    x_test = scaler.transform(
        test_features[
            feature_names
        ]
    )

    model = LogisticRegression(
        penalty="l2",
        C=1.0,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=1000,
        tol=1e-4,
        random_state=RANDOM_STATE,
    )

    model.fit(
        x_train,
        y_train,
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

    threshold = select_best_f1_threshold(
        y_true=y_valid,
        probabilities=validation_probabilities,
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

    print(
        f"Validation PR-AUC："
        f"{validation_metrics['pr_auc']:.4f}，"
        f"F1：{validation_metrics['f1']:.4f}"
    )

    print(
        f"Test ROC-AUC："
        f"{test_metrics['roc_auc']:.4f}"
    )

    print(
        f"Test PR-AUC："
        f"{test_metrics['pr_auc']:.4f}"
    )

    print(
        f"Test PR-AUC Lift："
        f"{test_metrics['pr_auc_lift_over_prevalence']:.4f}"
    )

    print(
        f"Test F1："
        f"{test_metrics['f1']:.4f}"
    )

    print(
        f"Test Precision："
        f"{test_metrics['precision']:.4f}"
    )

    print(
        f"Test Recall："
        f"{test_metrics['recall']:.4f}"
    )

    return (
        [
            validation_metrics,
            test_metrics,
        ],
        model,
        scaler,
    )


# ============================================================
# 9. 读取已有 TF-IDF 与融合结果
# ============================================================

def load_existing_model_results() -> pd.DataFrame:
    results = []

    if TFIDF_METRICS_PATH.exists():
        tfidf_df = pd.read_csv(
            TFIDF_METRICS_PATH
        )

        tfidf_df["model"] = (
            "TF-IDF only"
        )

        results.append(
            tfidf_df
        )

    if COMBINED_METRICS_PATH.exists():
        combined_df = pd.read_csv(
            COMBINED_METRICS_PATH
        )

        combined_rows = combined_df[
            combined_df["model"]
            == "TF-IDF + Metadata Logistic Regression"
        ].copy()

        if len(combined_rows) > 0:
            combined_rows["model"] = (
                "TF-IDF + Metadata"
            )

            results.append(
                combined_rows
            )

    if not results:
        return pd.DataFrame()

    return pd.concat(
        results,
        ignore_index=True,
        sort=False,
    )


# ============================================================
# 10. 保存测试集柱状图
# ============================================================

def save_test_comparison_chart(
    test_results: pd.DataFrame,
) -> None:
    plot_df = (
        test_results
        .sort_values(
            "pr_auc",
            ascending=True,
        )
        .copy()
    )

    plt.figure(
        figsize=(10, 7)
    )

    plt.barh(
        plot_df["model"],
        plot_df["pr_auc"],
    )

    plt.axvline(
        x=float(
            plot_df["prevalence"].iloc[0]
        ),
        linestyle="--",
        label="Random baseline",
    )

    plt.xlabel(
        "Test PR-AUC"
    )

    plt.ylabel(
        "Model"
    )

    plt.title(
        "Ablation Study: Test PR-AUC"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "ablation_test_pr_auc.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()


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

    train_features = build_all_metadata(
        train_df
    )

    valid_features = build_all_metadata(
        valid_df
    )

    test_features = build_all_metadata(
        test_df
    )

    all_metrics = []

    coefficient_rows = []

    # --------------------------------------------------------
    # 逐组运行 Metadata 消融实验
    # --------------------------------------------------------

    for model_name, feature_names in FEATURE_GROUPS.items():
        (
            metrics,
            model,
            scaler,
        ) = run_single_ablation(
            model_name=model_name,
            feature_names=feature_names,
            train_features=train_features,
            valid_features=valid_features,
            test_features=test_features,
            y_train=y_train,
            y_valid=y_valid,
            y_test=y_test,
        )

        all_metrics.extend(
            metrics
        )

        for feature_name, coefficient in zip(
            feature_names,
            model.coef_[0],
        ):
            coefficient_rows.append(
                {
                    "model": model_name,
                    "feature": feature_name,
                    "coefficient": coefficient,
                    "absolute_coefficient": abs(
                        coefficient
                    ),
                }
            )

        safe_model_name = (
            model_name
            .lower()
            .replace(" ", "_")
            .replace("+", "plus")
            .replace("-", "_")
        )

        joblib.dump(
            model,
            MODEL_DIR
            / f"{safe_model_name}_model.joblib",
        )

        joblib.dump(
            scaler,
            MODEL_DIR
            / f"{safe_model_name}_scaler.joblib",
        )

    # --------------------------------------------------------
    # 添加已有 TF-IDF 与完整融合结果
    # --------------------------------------------------------

    ablation_metrics_df = pd.DataFrame(
        all_metrics
    )

    existing_results = (
        load_existing_model_results()
    )

    if len(existing_results) > 0:
        all_results_df = pd.concat(
            [
                ablation_metrics_df,
                existing_results,
            ],
            ignore_index=True,
            sort=False,
        )
    else:
        all_results_df = (
            ablation_metrics_df
        )

    # --------------------------------------------------------
    # 保存全部指标
    # --------------------------------------------------------

    all_results_df.to_csv(
        OUTPUT_DIR
        / "ablation_all_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 测试集结果
    # --------------------------------------------------------

    test_results = all_results_df[
        all_results_df["split"]
        == "test"
    ].copy()

    test_results = test_results.sort_values(
        "pr_auc",
        ascending=False,
    )

    test_results.to_csv(
        OUTPUT_DIR
        / "ablation_test_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 计算相对于 TF-IDF baseline 的提升
    # --------------------------------------------------------

    tfidf_rows = test_results[
        test_results["model"]
        == "TF-IDF only"
    ]

    if len(tfidf_rows) == 1:
        baseline_pr_auc = float(
            tfidf_rows.iloc[0]["pr_auc"]
        )

        baseline_f1 = float(
            tfidf_rows.iloc[0]["f1"]
        )

        test_results[
            "pr_auc_absolute_improvement_over_tfidf"
        ] = (
            test_results["pr_auc"]
            - baseline_pr_auc
        )

        test_results[
            "pr_auc_relative_improvement_over_tfidf_pct"
        ] = (
            (
                test_results["pr_auc"]
                - baseline_pr_auc
            )
            / baseline_pr_auc
            * 100
        )

        test_results[
            "f1_absolute_improvement_over_tfidf"
        ] = (
            test_results["f1"]
            - baseline_f1
        )

        test_results[
            "f1_relative_improvement_over_tfidf_pct"
        ] = (
            (
                test_results["f1"]
                - baseline_f1
            )
            / baseline_f1
            * 100
        )

        test_results.to_csv(
            OUTPUT_DIR
            / "ablation_test_comparison_with_improvement.csv",
            index=False,
            encoding="utf-8-sig",
        )

    # --------------------------------------------------------
    # 保存系数
    # --------------------------------------------------------

    coefficient_df = pd.DataFrame(
        coefficient_rows
    )

    coefficient_df = coefficient_df.sort_values(
        [
            "model",
            "absolute_coefficient",
        ],
        ascending=[
            True,
            False,
        ],
    )

    coefficient_df.to_csv(
        OUTPUT_DIR
        / "ablation_coefficients.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 图表
    # --------------------------------------------------------

    save_test_comparison_chart(
        test_results
    )

    # --------------------------------------------------------
    # 打印最终结果
    # --------------------------------------------------------

    display_columns = [
        "model",
        "roc_auc",
        "pr_auc",
        "pr_auc_lift_over_prevalence",
        "precision",
        "recall",
        "f1",
    ]

    available_columns = [
        column
        for column in display_columns
        if column in test_results.columns
    ]

    print("\n" + "=" * 76)
    print("测试集消融实验最终排名")
    print("=" * 76)

    print(
        test_results[
            available_columns
        ].to_string(
            index=False
        )
    )

    print("\n结果已保存至：")
    print(
        OUTPUT_DIR
    )

    print("\n重点文件：")

    print(
        OUTPUT_DIR
        / "ablation_test_comparison.csv"
    )

    print(
        OUTPUT_DIR
        / "ablation_test_comparison_with_improvement.csv"
    )

    print(
        OUTPUT_DIR
        / "ablation_coefficients.csv"
    )

    print(
        OUTPUT_DIR
        / "ablation_test_pr_auc.png"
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