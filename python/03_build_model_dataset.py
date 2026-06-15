from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


# ============================================================
# 1. 路径和核心参数
# ============================================================

# The repository root is the parent directory of the ``python`` folder.
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Place the raw review file at:
# data/raw/all_valid_reviews_read_from_json.csv
DATA_PATH = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "all_valid_reviews_read_from_json.csv"
)

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
AUDIT_DIR = PROJECT_DIR / "outputs" / "dataset_build"

MIN_EXPOSURE_DAYS = 90
MIN_REVIEWS_PER_GAME = 30

TRAIN_TARGET = 0.70
VALID_TARGET = 0.15
TEST_TARGET = 0.15

# 尝试多个随机种子，从中选择行数和正样本比例最均衡的一次
NUMBER_OF_SPLIT_TRIALS = 300


# ============================================================
# 2. 创建文件夹
# ============================================================

def create_folders() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. 读取和基础清理
# ============================================================

def load_and_clean_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"没有找到数据文件：\n{DATA_PATH}"
        )

    print("=" * 75)
    print("读取原始 Steam 评论数据")
    print(f"数据路径：{DATA_PATH}")
    print("=" * 75)

    df = pd.read_csv(
        DATA_PATH,
        low_memory=False,
    )

    print(f"原始评论数：{len(df):,}")
    print(f"原始游戏数：{df['gameid'].nunique():,}")

    required_columns = [
        "gameid",
        "recommendationid",
        "review",
        "voted_up",
        "timestamp_created",
        "votes_up",
        "votes_funny",
        "comment_count",
        "playtime_forever",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"缺少必要变量：{missing_columns}"
        )

    # 删除没有正文的评论
    df = df.dropna(
        subset=[
            "gameid",
            "recommendationid",
            "review",
            "timestamp_created",
            "votes_up",
        ]
    ).copy()

    df["review"] = (
        df["review"]
        .astype(str)
        .str.strip()
    )

    df = df[
        df["review"].str.len() > 0
    ].copy()

    df["votes_up"] = pd.to_numeric(
        df["votes_up"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["votes_up"]
    ).copy()

    df = df[
        df["votes_up"] >= 0
    ].copy()

    df["review_datetime"] = pd.to_datetime(
        df["timestamp_created"],
        unit="s",
        utc=True,
        errors="coerce",
    )

    df = df.dropna(
        subset=["review_datetime"]
    ).copy()

    # 推荐变量统一为 0/1
    if df["voted_up"].dtype == bool:
        df["voted_up"] = df["voted_up"].astype(int)
    else:
        voted_up_mapping = {
            "true": 1,
            "false": 0,
            "1": 1,
            "0": 0,
            "yes": 1,
            "no": 0,
        }

        converted = (
            df["voted_up"]
            .astype(str)
            .str.lower()
            .str.strip()
            .map(voted_up_mapping)
        )

        numeric_original = pd.to_numeric(
            df["voted_up"],
            errors="coerce",
        )

        df["voted_up"] = converted.fillna(
            numeric_original
        )

    df = df.dropna(
        subset=["voted_up"]
    ).copy()

    df["voted_up"] = (
        df["voted_up"]
        .astype(int)
        .clip(0, 1)
    )

    return df


# ============================================================
# 4. 曝光时间与游戏评论数量筛选
# ============================================================

def apply_sample_filters(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    reference_date = df["review_datetime"].max()

    exposure_cutoff = (
        reference_date
        - pd.Timedelta(days=MIN_EXPOSURE_DAYS)
    )

    filtered = df[
        df["review_datetime"] <= exposure_cutoff
    ].copy()

    game_counts = (
        filtered.groupby("gameid")
        .size()
    )

    valid_games = game_counts[
        game_counts >= MIN_REVIEWS_PER_GAME
    ].index

    filtered = filtered[
        filtered["gameid"].isin(valid_games)
    ].copy()

    return filtered, reference_date, exposure_cutoff


# ============================================================
# 5. 构造正式标签
# ============================================================

def create_final_label(
    df: pd.DataFrame,
) -> pd.DataFrame:
    labelled = df.copy()

    game_q80 = (
        labelled.groupby("gameid")["votes_up"]
        .transform(
            lambda series: series.quantile(
                0.80,
                interpolation="higher",
            )
        )
    )

    labelled["helpfulness_threshold"] = np.maximum(
        game_q80,
        2,
    )

    labelled["label_high_helpfulness"] = (
        labelled["votes_up"]
        >= labelled["helpfulness_threshold"]
    ).astype(int)

    return labelled


# ============================================================
# 6. 文本规范化
# ============================================================

def normalize_text(text: str) -> str:
    """
    只用于识别重复文本。

    不替换原始 review，模型训练仍使用原始文本。
    """
    text = str(text).lower().strip()

    # 多个空白字符合并成一个空格
    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text


def remove_duplicate_texts(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    删除所有出现超过一次的规范化文本。

    不是只保留第一条，因为同一文本在不同游戏里可能有不同标签。
    如果只保留第一条，选择哪一条会带有任意性。
    """
    result = df.copy()

    result["normalized_review"] = (
        result["review"]
        .map(normalize_text)
    )

    duplicate_mask = result.duplicated(
        subset=["normalized_review"],
        keep=False,
    )

    removed_duplicates = result[
        duplicate_mask
    ].copy()

    result = result[
        ~duplicate_mask
    ].copy()

    return result, removed_duplicates


# ============================================================
# 7. 创建安全的基础特征
# ============================================================

def create_basic_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    result = df.copy()

    result["review_char_count"] = (
        result["review"].str.len()
    )

    result["review_word_count"] = (
        result["review"]
        .str.split()
        .str.len()
    )

    result["review_sentence_count"] = (
        result["review"]
        .str.count(r"[.!?]+")
        .clip(lower=1)
    )

    result["exclamation_count"] = (
        result["review"]
        .str.count("!")
    )

    result["question_count"] = (
        result["review"]
        .str.count(r"\?")
    )

    result["digit_count"] = (
        result["review"]
        .str.count(r"\d")
    )

    result["uppercase_count"] = (
        result["review"]
        .str.count(r"[A-Z]")
    )

    result["alphabetic_count"] = (
        result["review"]
        .str.count(r"[A-Za-z]")
    )

    result["uppercase_ratio"] = np.where(
        result["alphabetic_count"] > 0,
        result["uppercase_count"]
        / result["alphabetic_count"],
        0.0,
    )

    result["digit_ratio"] = np.where(
        result["review_char_count"] > 0,
        result["digit_count"]
        / result["review_char_count"],
        0.0,
    )

    result["average_word_length"] = np.where(
        result["review_word_count"] > 0,
        result["review_char_count"]
        / result["review_word_count"],
        0.0,
    )

    return result


# ============================================================
# 8. 按游戏划分数据
# ============================================================

def evaluate_split(
    df: pd.DataFrame,
    train_index: np.ndarray,
    valid_index: np.ndarray,
    test_index: np.ndarray,
) -> float:
    total_rows = len(df)
    overall_positive_rate = (
        df["label_high_helpfulness"].mean()
    )

    split_information = [
        (
            train_index,
            TRAIN_TARGET,
        ),
        (
            valid_index,
            VALID_TARGET,
        ),
        (
            test_index,
            TEST_TARGET,
        ),
    ]

    row_error = 0.0
    prevalence_error = 0.0

    for indices, target_fraction in split_information:
        subset = df.iloc[indices]

        actual_fraction = len(subset) / total_rows

        row_error += abs(
            actual_fraction - target_fraction
        )

        subset_positive_rate = (
            subset["label_high_helpfulness"].mean()
        )

        prevalence_error += abs(
            subset_positive_rate
            - overall_positive_rate
        )

    # 正样本比例的稳定性给予更高权重
    return row_error + 2.0 * prevalence_error


def find_best_group_split(
    df: pd.DataFrame,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    float,
]:
    indices = np.arange(
        len(df)
    )

    groups = (
        df["gameid"]
        .astype(str)
        .to_numpy()
    )

    best_score = np.inf
    best_train_index = None
    best_valid_index = None
    best_test_index = None
    best_seed = None

    for seed in range(NUMBER_OF_SPLIT_TRIALS):
        first_splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.30,
            random_state=seed,
        )

        train_index, temporary_index = next(
            first_splitter.split(
                indices,
                groups=groups,
            )
        )

        temporary_groups = groups[
            temporary_index
        ]

        second_splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.50,
            random_state=seed + 10000,
        )

        temporary_relative_indices = np.arange(
            len(temporary_index)
        )

        valid_relative, test_relative = next(
            second_splitter.split(
                temporary_relative_indices,
                groups=temporary_groups,
            )
        )

        valid_index = temporary_index[
            valid_relative
        ]

        test_index = temporary_index[
            test_relative
        ]

        score = evaluate_split(
            df=df,
            train_index=train_index,
            valid_index=valid_index,
            test_index=test_index,
        )

        if score < best_score:
            best_score = score
            best_train_index = train_index
            best_valid_index = valid_index
            best_test_index = test_index
            best_seed = seed

    if (
        best_train_index is None
        or best_valid_index is None
        or best_test_index is None
    ):
        raise RuntimeError(
            "没有成功创建训练集、验证集和测试集。"
        )

    return (
        best_train_index,
        best_valid_index,
        best_test_index,
        best_seed,
        best_score,
    )


# ============================================================
# 9. 检查数据泄漏
# ============================================================

def check_split_leakage(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    train_games = set(
        train_df["gameid"]
    )

    valid_games = set(
        valid_df["gameid"]
    )

    test_games = set(
        test_df["gameid"]
    )

    train_texts = set(
        train_df["normalized_review"]
    )

    valid_texts = set(
        valid_df["normalized_review"]
    )

    test_texts = set(
        test_df["normalized_review"]
    )

    checks = {
        "train_valid_game_overlap": len(
            train_games & valid_games
        ),
        "train_test_game_overlap": len(
            train_games & test_games
        ),
        "valid_test_game_overlap": len(
            valid_games & test_games
        ),
        "train_valid_text_overlap": len(
            train_texts & valid_texts
        ),
        "train_test_text_overlap": len(
            train_texts & test_texts
        ),
        "valid_test_text_overlap": len(
            valid_texts & test_texts
        ),
    }

    print("\n" + "=" * 75)
    print("数据泄漏检查")
    print("=" * 75)

    for check_name, overlap_count in checks.items():
        print(
            f"{check_name}: {overlap_count:,}"
        )

        if overlap_count != 0:
            raise ValueError(
                f"检测到数据泄漏："
                f"{check_name} = {overlap_count}"
            )


# ============================================================
# 10. 汇总划分结果
# ============================================================

def create_split_summary(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    all_rows = (
        len(train_df)
        + len(valid_df)
        + len(test_df)
    )

    rows = []

    for split_name, subset in [
        ("train", train_df),
        ("validation", valid_df),
        ("test", test_df),
    ]:
        positive_count = int(
            subset[
                "label_high_helpfulness"
            ].sum()
        )

        rows.append(
            {
                "split": split_name,
                "review_count": len(subset),
                "review_pct": round(
                    len(subset) / all_rows * 100,
                    4,
                ),
                "game_count": subset[
                    "gameid"
                ].nunique(),
                "positive_count": positive_count,
                "negative_count": (
                    len(subset)
                    - positive_count
                ),
                "positive_pct": round(
                    subset[
                        "label_high_helpfulness"
                    ].mean() * 100,
                    4,
                ),
                "earliest_review_date": str(
                    subset[
                        "review_datetime"
                    ].min()
                ),
                "latest_review_date": str(
                    subset[
                        "review_datetime"
                    ].max()
                ),
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# 11. 保存数据
# ============================================================

def save_datasets(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    removed_duplicates: pd.DataFrame,
    split_summary: pd.DataFrame,
    reference_date: pd.Timestamp,
    exposure_cutoff: pd.Timestamp,
    best_seed: int,
    best_score: float,
) -> None:
    # 正式模型数据中只保留预测时允许使用的变量
    safe_model_columns = [
        "recommendationid",
        "gameid",
        "review",
        "normalized_review",
        "voted_up",
        "review_datetime",
        "review_char_count",
        "review_word_count",
        "review_sentence_count",
        "exclamation_count",
        "question_count",
        "digit_count",
        "uppercase_count",
        "alphabetic_count",
        "uppercase_ratio",
        "digit_ratio",
        "average_word_length",
        "label_high_helpfulness",
    ]

    train_output = train_df[
        safe_model_columns
    ].copy()

    valid_output = valid_df[
        safe_model_columns
    ].copy()

    test_output = test_df[
        safe_model_columns
    ].copy()

    full_output = full_df[
        safe_model_columns
    ].copy()

    # 使用 gzip 压缩，减少磁盘占用
    train_output.to_csv(
        OUTPUT_DIR / "train.csv.gz",
        index=False,
        compression="gzip",
        encoding="utf-8",
    )

    valid_output.to_csv(
        OUTPUT_DIR / "validation.csv.gz",
        index=False,
        compression="gzip",
        encoding="utf-8",
    )

    test_output.to_csv(
        OUTPUT_DIR / "test.csv.gz",
        index=False,
        compression="gzip",
        encoding="utf-8",
    )

    full_output.to_csv(
        OUTPUT_DIR / "model_dataset_all.csv.gz",
        index=False,
        compression="gzip",
        encoding="utf-8",
    )

    split_summary.to_csv(
        AUDIT_DIR / "split_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # outcome audit 文件包含 votes_up，仅供标签和错误分析
    # 后续训练模型时不能把 votes_up 放入特征
    audit_columns = [
        "recommendationid",
        "gameid",
        "review_datetime",
        "votes_up",
        "helpfulness_threshold",
        "label_high_helpfulness",
    ]

    full_df[
        audit_columns
    ].to_csv(
        AUDIT_DIR / "outcome_audit.csv.gz",
        index=False,
        compression="gzip",
        encoding="utf-8",
    )

    removed_sample_size = min(
        1000,
        len(removed_duplicates),
    )

    if removed_sample_size > 0:
        removed_duplicates[
            [
                "gameid",
                "recommendationid",
                "review",
                "normalized_review",
                "votes_up",
                "label_high_helpfulness",
            ]
        ].sample(
            n=removed_sample_size,
            random_state=42,
        ).to_csv(
            AUDIT_DIR
            / "removed_duplicate_text_sample_1000.csv",
            index=False,
            encoding="utf-8-sig",
        )

    build_summary = pd.DataFrame(
        {
            "metric": [
                "reference_date",
                "exposure_cutoff",
                "minimum_exposure_days",
                "minimum_reviews_per_game",
                "final_reviews_after_duplicate_removal",
                "final_games",
                "final_positive_count",
                "final_positive_pct",
                "removed_duplicate_rows",
                "selected_split_seed",
                "selected_split_score",
            ],
            "value": [
                str(reference_date),
                str(exposure_cutoff),
                MIN_EXPOSURE_DAYS,
                MIN_REVIEWS_PER_GAME,
                len(full_df),
                full_df["gameid"].nunique(),
                int(
                    full_df[
                        "label_high_helpfulness"
                    ].sum()
                ),
                round(
                    full_df[
                        "label_high_helpfulness"
                    ].mean() * 100,
                    4,
                ),
                len(removed_duplicates),
                best_seed,
                best_score,
            ],
        }
    )

    build_summary.to_csv(
        AUDIT_DIR / "build_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# 12. 主程序
# ============================================================

def main() -> None:
    create_folders()

    df = load_and_clean_data()

    filtered_df, reference_date, exposure_cutoff = (
        apply_sample_filters(df)
    )

    print("\n" + "=" * 75)
    print("样本筛选结果")
    print("=" * 75)

    print(
        f"曝光时间和游戏数量筛选后评论数："
        f"{len(filtered_df):,}"
    )

    print(
        f"筛选后游戏数："
        f"{filtered_df['gameid'].nunique():,}"
    )

    labelled_df = create_final_label(
        filtered_df
    )

    print(
        f"标签正样本数："
        f"{labelled_df['label_high_helpfulness'].sum():,}"
    )

    print(
        f"标签正样本比例："
        f"{labelled_df['label_high_helpfulness'].mean() * 100:.2f}%"
    )

    deduplicated_df, removed_duplicates = (
        remove_duplicate_texts(
            labelled_df
        )
    )

    print(
        f"\n删除重复文本涉及的评论数："
        f"{len(removed_duplicates):,}"
    )

    print(
        f"删除重复文本后剩余评论数："
        f"{len(deduplicated_df):,}"
    )

    featured_df = create_basic_features(
        deduplicated_df
    )

    (
        train_index,
        valid_index,
        test_index,
        best_seed,
        best_score,
    ) = find_best_group_split(
        featured_df
    )

    train_df = featured_df.iloc[
        train_index
    ].copy()

    valid_df = featured_df.iloc[
        valid_index
    ].copy()

    test_df = featured_df.iloc[
        test_index
    ].copy()

    check_split_leakage(
        train_df=train_df,
        valid_df=valid_df,
        test_df=test_df,
    )

    split_summary = create_split_summary(
        train_df=train_df,
        valid_df=valid_df,
        test_df=test_df,
    )

    print("\n" + "=" * 75)
    print("最终数据集划分")
    print("=" * 75)

    print(
        split_summary.to_string(
            index=False
        )
    )

    print(
        f"\n选中的随机种子：{best_seed}"
    )

    print(
        f"划分平衡评分：{best_score:.6f}"
    )

    save_datasets(
        full_df=featured_df,
        train_df=train_df,
        valid_df=valid_df,
        test_df=test_df,
        removed_duplicates=removed_duplicates,
        split_summary=split_summary,
        reference_date=reference_date,
        exposure_cutoff=exposure_cutoff,
        best_seed=best_seed,
        best_score=best_score,
    )

    print("\n" + "=" * 75)
    print("模型数据集构建完成")
    print("=" * 75)

    print("\n模型数据文件：")
    print(OUTPUT_DIR / "train.csv.gz")
    print(OUTPUT_DIR / "validation.csv.gz")
    print(OUTPUT_DIR / "test.csv.gz")
    print(OUTPUT_DIR / "model_dataset_all.csv.gz")

    print("\n审计文件：")
    print(AUDIT_DIR / "split_summary.csv")
    print(AUDIT_DIR / "build_summary.csv")
    print(AUDIT_DIR / "outcome_audit.csv.gz")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\n程序运行失败：")
        print(repr(error))
        sys.exit(1)