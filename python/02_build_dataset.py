from pathlib import Path
import sys

import numpy as np
import pandas as pd


# ============================================================
# 1. 路径和参数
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

OUTPUT_DIR = PROJECT_DIR / "outputs" / "label_audit"


# 至少发布多少天后，才允许进入标签分析
# 目的是避免过新的评论尚未获得足够曝光
MIN_EXPOSURE_DAYS = 90

# 每个游戏至少需要多少条符合条件的评论
# 数量太少时，“游戏内前20%”不够稳定
MIN_REVIEWS_PER_GAME = 30


# ============================================================
# 2. 工具函数
# ============================================================

def create_output_folder() -> None:
    """创建输出文件夹。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> pd.DataFrame:
    """读取原始评论数据。"""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"没有找到原始数据文件：\n{DATA_PATH}"
        )

    print("=" * 75)
    print("读取 Steam 评论数据")
    print(f"数据路径：{DATA_PATH}")
    print("=" * 75)

    df = pd.read_csv(
        DATA_PATH,
        low_memory=False,
    )

    print(f"原始行数：{len(df):,}")
    print(f"原始列数：{df.shape[1]}")

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """执行最基础的数据清理。"""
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

    cleaned = df.copy()

    # 删除评论正文缺失的记录
    cleaned = cleaned.dropna(subset=["review"]).copy()

    # 转换为字符串并删除首尾空格
    cleaned["review"] = (
        cleaned["review"]
        .astype(str)
        .str.strip()
    )

    # 删除空字符串评论
    cleaned = cleaned[
        cleaned["review"].str.len() > 0
    ].copy()

    # Unix 时间戳转日期
    cleaned["review_datetime"] = pd.to_datetime(
        cleaned["timestamp_created"],
        unit="s",
        utc=True,
        errors="coerce",
    )

    # 确保投票变量为非负数
    numeric_columns = [
        "votes_up",
        "votes_funny",
        "comment_count",
        "playtime_forever",
    ]

    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(
            cleaned[column],
            errors="coerce",
        )

    cleaned = cleaned.dropna(
        subset=[
            "gameid",
            "recommendationid",
            "review_datetime",
            "votes_up",
        ]
    ).copy()

    cleaned = cleaned[
        cleaned["votes_up"] >= 0
    ].copy()

    # 文本长度变量仅用于审计
    cleaned["review_char_count"] = (
        cleaned["review"].str.len()
    )

    cleaned["review_word_count"] = (
        cleaned["review"]
        .str.split()
        .str.len()
    )

    # 是否为重复文本
    cleaned["is_duplicated_text"] = (
        cleaned.duplicated(
            subset=["review"],
            keep=False,
        )
    )

    return cleaned


def apply_exposure_filter(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """
    排除最新90天内发布的评论。

    由于没有单独保存数据抓取日期，
    这里使用数据中的最新评论时间作为保守参考点。
    """
    reference_date = df["review_datetime"].max()

    cutoff_date = reference_date - pd.Timedelta(
        days=MIN_EXPOSURE_DAYS
    )

    eligible = df[
        df["review_datetime"] <= cutoff_date
    ].copy()

    return eligible, reference_date, cutoff_date


def apply_game_size_filter(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """只保留拥有足够评论数量的游戏。"""
    game_counts = df.groupby("gameid").size()

    valid_game_ids = game_counts[
        game_counts >= MIN_REVIEWS_PER_GAME
    ].index

    filtered = df[
        df["gameid"].isin(valid_game_ids)
    ].copy()

    return filtered, game_counts


def create_candidate_labels(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """创建多种候选标签，比较正样本比例。"""
    labelled = df.copy()

    # --------------------------------------------------------
    # 候选方案1：全局 votes_up >= 2
    # 简单但没有控制不同游戏的热度
    # --------------------------------------------------------

    labelled["label_global_ge_2"] = (
        labelled["votes_up"] >= 2
    ).astype(int)

    # --------------------------------------------------------
    # 候选方案2：全局 votes_up >= 4
    # 4大约对应原始数据总体的90分位数
    # --------------------------------------------------------

    labelled["label_global_ge_4"] = (
        labelled["votes_up"] >= 4
    ).astype(int)

    # --------------------------------------------------------
    # 为每个游戏计算80分位数和90分位数
    # interpolation="higher" 保证阈值是实际存在的整数票数
    # --------------------------------------------------------

    q80_by_game = (
        labelled.groupby("gameid")["votes_up"]
        .transform(
            lambda series: series.quantile(
                0.80,
                interpolation="higher",
            )
        )
    )

    q90_by_game = (
        labelled.groupby("gameid")["votes_up"]
        .transform(
            lambda series: series.quantile(
                0.90,
                interpolation="higher",
            )
        )
    )

    # 每个游戏的80分位数阈值，但最低至少为2票
    labelled["game_q80_threshold"] = np.maximum(
        q80_by_game,
        2,
    )

    # 每个游戏的90分位数阈值，但最低至少为2票
    labelled["game_q90_threshold"] = np.maximum(
        q90_by_game,
        2,
    )

    # --------------------------------------------------------
    # 候选方案3：游戏内80分位数，并且至少2票
    # 目前最可能采用的方案
    # --------------------------------------------------------

    labelled["label_game_q80_min2"] = (
        labelled["votes_up"]
        >= labelled["game_q80_threshold"]
    ).astype(int)

    # --------------------------------------------------------
    # 候选方案4：游戏内90分位数，并且至少2票
    # 正样本更严格，但可能过少
    # --------------------------------------------------------

    labelled["label_game_q90_min2"] = (
        labelled["votes_up"]
        >= labelled["game_q90_threshold"]
    ).astype(int)

    # --------------------------------------------------------
    # 候选方案5：游戏内 percentile rank 前20%
    # 同票数可能导致正样本率偏离20%
    # 主要作为对比
    # --------------------------------------------------------

    labelled["vote_percentile_within_game"] = (
        labelled.groupby("gameid")["votes_up"]
        .rank(
            method="average",
            pct=True,
        )
    )

    labelled["label_rank_top20_min1"] = (
        (
            labelled["vote_percentile_within_game"]
            >= 0.80
        )
        & (labelled["votes_up"] >= 1)
    ).astype(int)

    return labelled


def create_label_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """汇总不同标签方案的正负样本数量。"""
    label_columns = [
        "label_global_ge_2",
        "label_global_ge_4",
        "label_game_q80_min2",
        "label_game_q90_min2",
        "label_rank_top20_min1",
    ]

    rows = []

    for label_column in label_columns:
        positive_count = int(df[label_column].sum())
        negative_count = int(
            len(df) - positive_count
        )

        game_positive_counts = (
            df.groupby("gameid")[label_column]
            .sum()
        )

        games_with_positive = int(
            (game_positive_counts > 0).sum()
        )

        games_without_positive = int(
            (game_positive_counts == 0).sum()
        )

        rows.append(
            {
                "label_definition": label_column,
                "total_reviews": len(df),
                "positive_count": positive_count,
                "negative_count": negative_count,
                "positive_pct": round(
                    positive_count / len(df) * 100,
                    4,
                ),
                "games_total": df["gameid"].nunique(),
                "games_with_positive": games_with_positive,
                "games_without_positive": games_without_positive,
            }
        )

    return pd.DataFrame(rows)


def create_game_level_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """生成每个游戏的标签与投票情况。"""
    game_summary = (
        df.groupby("gameid")
        .agg(
            review_count=(
                "recommendationid",
                "count",
            ),
            votes_up_mean=(
                "votes_up",
                "mean",
            ),
            votes_up_median=(
                "votes_up",
                "median",
            ),
            votes_up_max=(
                "votes_up",
                "max",
            ),
            zero_vote_pct=(
                "votes_up",
                lambda series: (
                    series.eq(0).mean() * 100
                ),
            ),
            q80_threshold=(
                "game_q80_threshold",
                "first",
            ),
            q90_threshold=(
                "game_q90_threshold",
                "first",
            ),
            q80_positive_count=(
                "label_game_q80_min2",
                "sum",
            ),
            q90_positive_count=(
                "label_game_q90_min2",
                "sum",
            ),
        )
        .reset_index()
    )

    game_summary["q80_positive_pct"] = (
        game_summary["q80_positive_count"]
        / game_summary["review_count"]
        * 100
    )

    game_summary["q90_positive_pct"] = (
        game_summary["q90_positive_count"]
        / game_summary["review_count"]
        * 100
    )

    return game_summary


def create_vote_frequency(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """统计 helpful votes 的频数分布。"""
    frequency = (
        df["votes_up"]
        .value_counts(dropna=False)
        .sort_index()
        .rename_axis("votes_up")
        .reset_index(name="review_count")
    )

    frequency["review_pct"] = (
        frequency["review_count"]
        / len(df)
        * 100
    )

    frequency["cumulative_pct"] = (
        frequency["review_pct"].cumsum()
    )

    return frequency


def print_summary(
    original_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    exposure_df: pd.DataFrame,
    final_df: pd.DataFrame,
    reference_date: pd.Timestamp,
    cutoff_date: pd.Timestamp,
    label_summary: pd.DataFrame,
) -> None:
    """打印核心结果。"""
    print("\n" + "=" * 75)
    print("基础清理结果")
    print("=" * 75)

    print(f"原始评论数：{len(original_df):,}")
    print(f"清理后评论数：{len(cleaned_df):,}")
    print(
        f"重复文本涉及的评论数："
        f"{cleaned_df['is_duplicated_text'].sum():,}"
    )
    print(
        f"重复文本评论比例："
        f"{cleaned_df['is_duplicated_text'].mean() * 100:.2f}%"
    )

    print(f"\n数据中最新评论日期：{reference_date}")
    print(f"90天曝光筛选截止日期：{cutoff_date}")
    print(
        f"排除过新评论后剩余："
        f"{len(exposure_df):,}"
    )

    print(
        f"\n至少有 {MIN_REVIEWS_PER_GAME} 条有效评论的游戏数："
        f"{final_df['gameid'].nunique():,}"
    )
    print(
        f"最终进入标签审计的评论数："
        f"{len(final_df):,}"
    )

    print("\n" + "=" * 75)
    print("候选标签结果")
    print("=" * 75)

    print(
        label_summary.to_string(
            index=False
        )
    )


def save_outputs(
    cleaned_df: pd.DataFrame,
    exposure_df: pd.DataFrame,
    labelled_df: pd.DataFrame,
    game_counts: pd.Series,
    label_summary: pd.DataFrame,
    game_summary: pd.DataFrame,
    vote_frequency: pd.DataFrame,
    reference_date: pd.Timestamp,
    cutoff_date: pd.Timestamp,
) -> None:
    """保存全部审计结果。"""
    cleaning_summary = pd.DataFrame(
        {
            "metric": [
                "cleaned_reviews",
                "eligible_after_exposure_filter",
                "final_label_audit_reviews",
                "final_games",
                "reference_date",
                "exposure_cutoff_date",
                "minimum_exposure_days",
                "minimum_reviews_per_game",
                "duplicated_text_rows",
                "duplicated_text_pct",
            ],
            "value": [
                len(cleaned_df),
                len(exposure_df),
                len(labelled_df),
                labelled_df["gameid"].nunique(),
                str(reference_date),
                str(cutoff_date),
                MIN_EXPOSURE_DAYS,
                MIN_REVIEWS_PER_GAME,
                int(
                    cleaned_df[
                        "is_duplicated_text"
                    ].sum()
                ),
                round(
                    cleaned_df[
                        "is_duplicated_text"
                    ].mean() * 100,
                    4,
                ),
            ],
        }
    )

    cleaning_summary.to_csv(
        OUTPUT_DIR / "cleaning_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    label_summary.to_csv(
        OUTPUT_DIR / "candidate_label_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    game_summary.to_csv(
        OUTPUT_DIR / "game_level_label_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    vote_frequency.to_csv(
        OUTPUT_DIR / "votes_up_frequency.csv",
        index=False,
        encoding="utf-8-sig",
    )

    game_counts.rename(
        "eligible_review_count_before_game_filter"
    ).reset_index().to_csv(
        OUTPUT_DIR / "game_review_counts.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 保存一份随机样本，便于人工检查标签是否合理
    sample_size = min(
        500,
        len(labelled_df),
    )

    sample_columns = [
        "gameid",
        "recommendationid",
        "review",
        "voted_up",
        "review_datetime",
        "votes_up",
        "votes_funny",
        "comment_count",
        "playtime_forever",
        "review_char_count",
        "review_word_count",
        "is_duplicated_text",
        "game_q80_threshold",
        "game_q90_threshold",
        "label_global_ge_2",
        "label_global_ge_4",
        "label_game_q80_min2",
        "label_game_q90_min2",
        "label_rank_top20_min1",
    ]

    labelled_df[
        sample_columns
    ].sample(
        n=sample_size,
        random_state=42,
    ).to_csv(
        OUTPUT_DIR / "labelled_random_sample_500.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 暂时不导出完整416k标签数据，等标签定义最终确定后再生成
    print("\n输出文件已保存至：")
    print(OUTPUT_DIR)

    for path in sorted(OUTPUT_DIR.glob("*")):
        print(f"  - {path.name}")


def main() -> None:
    create_output_folder()

    original_df = load_data()

    cleaned_df = clean_data(
        original_df
    )

    exposure_df, reference_date, cutoff_date = (
        apply_exposure_filter(
            cleaned_df
        )
    )

    game_filtered_df, game_counts = (
        apply_game_size_filter(
            exposure_df
        )
    )

    labelled_df = create_candidate_labels(
        game_filtered_df
    )

    label_summary = create_label_summary(
        labelled_df
    )

    game_summary = create_game_level_summary(
        labelled_df
    )

    vote_frequency = create_vote_frequency(
        labelled_df
    )

    print_summary(
        original_df=original_df,
        cleaned_df=cleaned_df,
        exposure_df=exposure_df,
        final_df=labelled_df,
        reference_date=reference_date,
        cutoff_date=cutoff_date,
        label_summary=label_summary,
    )

    save_outputs(
        cleaned_df=cleaned_df,
        exposure_df=exposure_df,
        labelled_df=labelled_df,
        game_counts=game_counts,
        label_summary=label_summary,
        game_summary=game_summary,
        vote_frequency=vote_frequency,
        reference_date=reference_date,
        cutoff_date=cutoff_date,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\n程序运行失败：")
        print(repr(error))
        sys.exit(1)