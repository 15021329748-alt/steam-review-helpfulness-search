from pathlib import Path
import sys

import numpy as np
import pandas as pd


# ============================================================
# 1. 路径设置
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

AUDIT_DIR = PROJECT_DIR / "outputs" / "audit"
DATA_DIR = PROJECT_DIR / "data"
NOTEBOOK_DIR = PROJECT_DIR / "notebooks"
SRC_DIR = PROJECT_DIR / "src"
MODEL_DIR = PROJECT_DIR / "models"
APP_DIR = PROJECT_DIR / "app"


def create_project_folders() -> None:
    """创建项目文件夹。"""
    folders = [
        AUDIT_DIR,
        DATA_DIR,
        NOTEBOOK_DIR,
        SRC_DIR,
        MODEL_DIR,
        APP_DIR,
    ]

    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)


def find_candidate_columns(columns: list[str]) -> dict[str, list[str]]:
    """
    根据列名寻找可能的重要变量。

    这里只是初步识别，最终需要根据真实列名人工确认。
    """
    keyword_groups = {
        "review_text": [
            "review",
            "review_text",
            "text",
            "content",
        ],
        "game_id": [
            "appid",
            "app_id",
            "game_id",
            "game",
            "product_id",
        ],
        "review_id": [
            "recommendationid",
            "recommendation_id",
            "review_id",
            "id",
        ],
        "helpful_votes": [
            "votes_up",
            "helpful",
            "helpful_votes",
            "vote_up",
            "weighted_vote_score",
        ],
        "funny_votes": [
            "votes_funny",
            "funny",
            "funny_votes",
        ],
        "comment_count": [
            "comment_count",
            "comments",
            "num_comments",
        ],
        "recommendation": [
            "voted_up",
            "recommended",
            "recommend",
            "positive",
        ],
        "timestamp": [
            "timestamp_created",
            "timestamp_updated",
            "created_at",
            "review_date",
            "date",
            "time",
        ],
        "playtime": [
            "playtime_forever",
            "playtime_at_review",
            "playtime",
            "hours",
        ],
        "language": [
            "language",
            "lang",
        ],
        "user": [
            "steamid",
            "user_id",
            "author",
            "reviewer",
        ],
    }

    lower_columns = {column: column.lower() for column in columns}

    results = {}

    for group_name, keywords in keyword_groups.items():
        matches = []

        for original_column, lower_column in lower_columns.items():
            if any(keyword in lower_column for keyword in keywords):
                matches.append(original_column)

        results[group_name] = matches

    return results


def build_column_summary(df: pd.DataFrame) -> pd.DataFrame:
    """生成每个变量的类型、缺失率和示例值。"""
    rows = []

    for column in df.columns:
        series = df[column]

        non_null_values = series.dropna()

        if len(non_null_values) > 0:
            sample_values = (
                non_null_values.astype(str)
                .drop_duplicates()
                .head(3)
                .tolist()
            )
            sample_text = " | ".join(sample_values)
        else:
            sample_text = ""

        rows.append(
            {
                "column": column,
                "dtype": str(series.dtype),
                "rows": len(df),
                "non_null_count": int(series.notna().sum()),
                "missing_count": int(series.isna().sum()),
                "missing_pct": round(series.isna().mean() * 100, 4),
                "n_unique": int(series.nunique(dropna=True)),
                "sample_values": sample_text[:500],
            }
        )

    return pd.DataFrame(rows)


def choose_review_text_column(
    df: pd.DataFrame,
    candidate_columns: list[str],
) -> str | None:
    """
    从候选列中寻找最像评论正文的变量。

    判断依据是字符串平均长度。
    """
    valid_candidates = [
        column
        for column in candidate_columns
        if column in df.columns
    ]

    if not valid_candidates:
        return None

    average_lengths = {}

    for column in valid_candidates:
        sample = df[column].dropna().astype(str).head(10000)

        if len(sample) > 0:
            average_lengths[column] = sample.str.len().mean()

    if not average_lengths:
        return None

    return max(average_lengths, key=average_lengths.get)


def audit_review_text(
    df: pd.DataFrame,
    text_column: str,
) -> pd.DataFrame:
    """计算评论文本长度的基本统计量。"""
    text = df[text_column].fillna("").astype(str)

    character_length = text.str.len()
    word_length = text.str.split().str.len()

    summary = pd.DataFrame(
        {
            "metric": [
                "total_rows",
                "empty_text_rows",
                "empty_text_pct",
                "mean_characters",
                "median_characters",
                "p25_characters",
                "p75_characters",
                "p90_characters",
                "p95_characters",
                "mean_words",
                "median_words",
                "p90_words",
                "p95_words",
            ],
            "value": [
                len(df),
                int((character_length == 0).sum()),
                round((character_length == 0).mean() * 100, 4),
                round(character_length.mean(), 4),
                round(character_length.median(), 4),
                round(character_length.quantile(0.25), 4),
                round(character_length.quantile(0.75), 4),
                round(character_length.quantile(0.90), 4),
                round(character_length.quantile(0.95), 4),
                round(word_length.mean(), 4),
                round(word_length.median(), 4),
                round(word_length.quantile(0.90), 4),
                round(word_length.quantile(0.95), 4),
            ],
        }
    )

    return summary


def main() -> None:
    create_project_folders()

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"没有找到数据文件：\n{DATA_PATH}\n"
            "请检查文件路径是否正确。"
        )

    print("=" * 70)
    print("开始读取 Steam 评论数据")
    print(f"数据路径：{DATA_PATH}")
    print("=" * 70)

    try:
        df = pd.read_csv(
            DATA_PATH,
            low_memory=False,
        )
    except UnicodeDecodeError:
        df = pd.read_csv(
            DATA_PATH,
            encoding="utf-8-sig",
            low_memory=False,
        )

    print(f"\n数据行数：{df.shape[0]:,}")
    print(f"数据列数：{df.shape[1]:,}")
    print(f"重复整行数量：{df.duplicated().sum():,}")

    print("\n全部列名：")
    for index, column in enumerate(df.columns, start=1):
        print(f"{index:>3}. {column}")

    # --------------------------------------------------------
    # 列汇总
    # --------------------------------------------------------

    column_summary = build_column_summary(df)

    column_summary_path = AUDIT_DIR / "column_summary.csv"
    column_summary.to_csv(
        column_summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 自动识别重要变量
    # --------------------------------------------------------

    candidate_columns = find_candidate_columns(df.columns.tolist())

    candidate_rows = []

    print("\n" + "=" * 70)
    print("自动识别的重要变量")
    print("=" * 70)

    for category, columns in candidate_columns.items():
        print(f"\n{category}:")
        if columns:
            for column in columns:
                print(f"  - {column}")
                candidate_rows.append(
                    {
                        "category": category,
                        "column": column,
                    }
                )
        else:
            print("  暂未识别到")

    candidate_summary = pd.DataFrame(candidate_rows)

    candidate_summary_path = AUDIT_DIR / "candidate_columns.csv"
    candidate_summary.to_csv(
        candidate_summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 评论文本检查
    # --------------------------------------------------------

    text_column = choose_review_text_column(
        df,
        candidate_columns.get("review_text", []),
    )

    if text_column is not None:
        print("\n" + "=" * 70)
        print(f"推测的评论正文变量：{text_column}")
        print("=" * 70)

        text_summary = audit_review_text(df, text_column)

        print(text_summary.to_string(index=False))

        text_summary.to_csv(
            AUDIT_DIR / "review_text_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )
    else:
        print("\n未能自动识别评论正文变量。")

    # --------------------------------------------------------
    # 数值变量描述统计
    # --------------------------------------------------------

    numeric_columns = df.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    print(f"\n数值变量数量：{len(numeric_columns)}")

    if numeric_columns:
        numeric_summary = (
            df[numeric_columns]
            .describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.90, 0.95, 0.99])
            .T
            .reset_index()
            .rename(columns={"index": "column"})
        )

        numeric_summary.to_csv(
            AUDIT_DIR / "numeric_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )

    # --------------------------------------------------------
    # 导出随机样本
    # --------------------------------------------------------

    sample_size = min(100, len(df))

    random_sample = df.sample(
        n=sample_size,
        random_state=42,
    )

    random_sample.to_csv(
        AUDIT_DIR / "random_sample_100.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 保存基本信息
    # --------------------------------------------------------

    info_path = AUDIT_DIR / "basic_info.txt"

    with open(info_path, "w", encoding="utf-8") as file:
        file.write(f"Data path: {DATA_PATH}\n")
        file.write(f"Rows: {df.shape[0]:,}\n")
        file.write(f"Columns: {df.shape[1]:,}\n")
        file.write(f"Duplicated rows: {df.duplicated().sum():,}\n")
        file.write(f"Detected review text column: {text_column}\n\n")

        file.write("Columns:\n")
        for index, column in enumerate(df.columns, start=1):
            file.write(f"{index}. {column}\n")

    print("\n" + "=" * 70)
    print("数据检查完成")
    print("=" * 70)

    print("\n生成的文件：")
    print(f"1. {column_summary_path}")
    print(f"2. {candidate_summary_path}")
    print(f"3. {AUDIT_DIR / 'numeric_summary.csv'}")
    print(f"4. {AUDIT_DIR / 'review_text_summary.csv'}")
    print(f"5. {AUDIT_DIR / 'random_sample_100.csv'}")
    print(f"6. {info_path}")

    print(
        "\n下一步将根据这些结果确定："
        "\n1. 评论质量标签"
        "\n2. 训练集和测试集划分方式"
        "\n3. 第一版 baseline 模型"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\n程序运行失败：")
        print(repr(error))
        sys.exit(1)