from pathlib import Path
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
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
# 1. 路径与参数
# ============================================================

# The repository root is the parent directory of the ``python`` folder.
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "minilm"
MODEL_DIR = PROJECT_DIR / "models" / "minilm"
EMBEDDING_DIR = PROJECT_DIR / "data" / "embeddings" / "minilm"

TRAIN_PATH = DATA_DIR / "train.csv.gz"
VALID_PATH = DATA_DIR / "validation.csv.gz"
TEST_PATH = DATA_DIR / "test.csv.gz"

TARGET_COLUMN = "label_high_helpfulness"
TEXT_COLUMN = "review"
RANDOM_STATE = 42

# Model resolution order:
# 1. MINILM_MODEL_PATH environment variable
# 2. models/pretrained/all-MiniLM-L6-v2 inside the repository
# 3. Download from Hugging Face
ENV_MODEL_PATH = os.getenv("MINILM_MODEL_PATH")
MODEL_CANDIDATES = [
    Path(ENV_MODEL_PATH).expanduser() if ENV_MODEL_PATH else None,
    PROJECT_DIR / "models" / "pretrained" / "all-MiniLM-L6-v2",
]
ONLINE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# GPU 可适当增大；CPU 内存不足时改成 16。
CPU_BATCH_SIZE = 32
GPU_BATCH_SIZE = 128

# MiniLM 分类模型参数
MAX_ITER = 1500
TOLERANCE = 1e-3

# 消融结果表明这组 Metadata 最有效。
METADATA_FEATURES = [
    "voted_up",
    "log_review_char_count",
    "log_review_word_count",
    "log_review_sentence_count",
    "average_word_length",
]


# ============================================================
# 2. 文件夹与数据读取
# ============================================================

def create_folders() -> None:
    for folder in [OUTPUT_DIR, MODEL_DIR, EMBEDDING_DIR]:
        folder.mkdir(parents=True, exist_ok=True)


def load_dataset(path: Path, split_name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"没有找到 {split_name}：\n{path}")

    df = pd.read_csv(path, compression="gzip", low_memory=False)

    required = [
        "recommendationid",
        "gameid",
        TEXT_COLUMN,
        "voted_up",
        "review_char_count",
        "review_word_count",
        "review_sentence_count",
        "average_word_length",
        TARGET_COLUMN,
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{split_name} 缺少变量：{missing}")

    df = df.dropna(subset=[TEXT_COLUMN, TARGET_COLUMN]).copy()
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str).str.strip()
    df = df[df[TEXT_COLUMN].str.len() > 0].copy()
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="raise").astype(int)
    return df.reset_index(drop=True)


def choose_model_source() -> str:
    for candidate in MODEL_CANDIDATES:
        if candidate is not None and candidate.exists():
            print(f"使用本地 MiniLM 模型：{candidate}")
            return str(candidate)

    if ENV_MODEL_PATH:
        raise FileNotFoundError(
            "MINILM_MODEL_PATH 已设置，但对应路径不存在：\n"
            f"{Path(ENV_MODEL_PATH).expanduser()}"
        )

    print(f"本地模型未找到，将下载：{ONLINE_MODEL_NAME}")
    return ONLINE_MODEL_NAME


# ============================================================
# 3. MiniLM Embedding
# ============================================================

def encode_or_load(
    model: SentenceTransformer,
    df: pd.DataFrame,
    split_name: str,
    batch_size: int,
) -> np.ndarray:
    embedding_path = EMBEDDING_DIR / f"{split_name}_embeddings.npy"

    if embedding_path.exists():
        embeddings = np.load(embedding_path)
        if embeddings.shape[0] != len(df):
            raise ValueError(
                f"{split_name} embedding 行数 {embeddings.shape[0]} "
                f"与数据行数 {len(df)} 不一致。请删除旧文件后重跑：{embedding_path}"
            )
        print(f"加载已有 {split_name} embeddings：{embeddings.shape}")
        return embeddings.astype(np.float32, copy=False)

    print(f"\n开始编码 {split_name}：{len(df):,} 条评论")
    embeddings = model.encode(
        df[TEXT_COLUMN].tolist(),
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32, copy=False)

    np.save(embedding_path, embeddings)
    print(f"已保存：{embedding_path}")
    print(f"形状：{embeddings.shape}")
    return embeddings


# ============================================================
# 4. Metadata
# ============================================================

def build_metadata(df: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(index=df.index)

    result["voted_up"] = pd.to_numeric(df["voted_up"], errors="coerce").fillna(0)

    result["log_review_char_count"] = np.log1p(
        pd.to_numeric(df["review_char_count"], errors="coerce").clip(lower=0)
    )
    result["log_review_word_count"] = np.log1p(
        pd.to_numeric(df["review_word_count"], errors="coerce").clip(lower=0)
    )
    result["log_review_sentence_count"] = np.log1p(
        pd.to_numeric(df["review_sentence_count"], errors="coerce").clip(lower=0)
    )
    result["average_word_length"] = pd.to_numeric(
        df["average_word_length"], errors="coerce"
    )

    result = result.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return result[METADATA_FEATURES]


def prepare_combined_features(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_embeddings: np.ndarray,
    valid_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
):
    scaler = StandardScaler()

    train_meta = scaler.fit_transform(build_metadata(train_df)).astype(np.float32)
    valid_meta = scaler.transform(build_metadata(valid_df)).astype(np.float32)
    test_meta = scaler.transform(build_metadata(test_df)).astype(np.float32)

    train_combined = np.hstack([train_embeddings, train_meta]).astype(np.float32)
    valid_combined = np.hstack([valid_embeddings, valid_meta]).astype(np.float32)
    test_combined = np.hstack([test_embeddings, test_meta]).astype(np.float32)

    return train_combined, valid_combined, test_combined, scaler


# ============================================================
# 5. 模型、阈值与评价
# ============================================================

def train_logistic(x_train: np.ndarray, y_train: np.ndarray, name: str):
    print(f"\n训练 {name}，特征形状：{x_train.shape}")

    model = LogisticRegression(
        penalty="l2",
        C=1.0,
        class_weight="balanced",
        solver="saga",
        max_iter=MAX_ITER,
        tol=TOLERANCE,
        random_state=RANDOM_STATE,
        verbose=0,
        n_jobs=-1,
    )

    convergence_warning = False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x_train, y_train)
        convergence_warning = any(
            issubclass(item.category, ConvergenceWarning) for item in caught
        )

    actual_iterations = int(model.n_iter_[0])
    converged = (actual_iterations < MAX_ITER) and not convergence_warning

    print(f"实际迭代次数：{actual_iterations}")
    print(f"收敛状态：{'已收敛' if converged else '可能未完全收敛'}")
    return model, converged, actual_iterations


def select_best_f1_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    precision = precision[:-1]
    recall = recall[:-1]

    denominator = precision + recall
    f1_values = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0,
    )
    return float(thresholds[int(np.argmax(f1_values))])


def calculate_metrics(
    model_name: str,
    split_name: str,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    converged: bool,
) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    prevalence = float(y_true.mean())
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    pr_auc = float(average_precision_score(y_true, probabilities))

    return {
        "model": model_name,
        "split": split_name,
        "threshold": threshold,
        "n_reviews": int(len(y_true)),
        "prevalence": prevalence,
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": pr_auc,
        "pr_auc_random_baseline": prevalence,
        "pr_auc_lift_over_prevalence": pr_auc / prevalence if prevalence > 0 else np.nan,
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "model_converged": converged,
    }


def evaluate_model(
    model_name: str,
    model,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    converged: bool,
):
    valid_prob = model.predict_proba(x_valid)[:, 1]
    test_prob = model.predict_proba(x_test)[:, 1]

    threshold = select_best_f1_threshold(y_valid, valid_prob)

    valid_metrics = calculate_metrics(
        model_name, "validation", y_valid, valid_prob, threshold, converged
    )
    test_metrics = calculate_metrics(
        model_name, "test", y_test, test_prob, threshold, converged
    )

    return valid_metrics, test_metrics, threshold, valid_prob, test_prob


def print_metrics(metrics: dict) -> None:
    print("\n" + "-" * 76)
    print(f"{metrics['model']} - {metrics['split']}")
    print("-" * 76)
    for key in [
        "roc_auc",
        "pr_auc",
        "pr_auc_lift_over_prevalence",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
    ]:
        print(f"{key}: {metrics[key]:.4f}")


# ============================================================
# 6. 保存预测，供语义检索重排序
# ============================================================

def save_split_predictions(
    df: pd.DataFrame,
    split_name: str,
    minilm_prob: np.ndarray,
    combined_prob: np.ndarray,
) -> None:
    output = df[
        [
            "recommendationid",
            "gameid",
            "review",
            "voted_up",
            "review_word_count",
            TARGET_COLUMN,
        ]
    ].copy()

    output.insert(0, "split", split_name)
    output["minilm_probability"] = minilm_prob
    output["minilm_metadata_probability"] = combined_prob

    output.to_csv(
        OUTPUT_DIR / f"{split_name}_retrieval_metadata.csv.gz",
        index=False,
        compression="gzip",
        encoding="utf-8",
    )


# ============================================================
# 7. 主程序
# ============================================================

def main() -> None:
    create_folders()

    train_df = load_dataset(TRAIN_PATH, "训练集")
    valid_df = load_dataset(VALID_PATH, "验证集")
    test_df = load_dataset(TEST_PATH, "测试集")

    y_train = train_df[TARGET_COLUMN].to_numpy()
    y_valid = valid_df[TARGET_COLUMN].to_numpy()
    y_test = test_df[TARGET_COLUMN].to_numpy()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = GPU_BATCH_SIZE if device == "cuda" else CPU_BATCH_SIZE

    print(f"运行设备：{device}")
    print(f"Embedding batch size：{batch_size}")

    model_source = choose_model_source()
    model_source_path = Path(model_source)
    encoder = SentenceTransformer(
        model_source,
        device=device,
        local_files_only=model_source_path.exists(),
    )

    train_embeddings = encode_or_load(
        encoder, train_df, "train", batch_size
    )
    valid_embeddings = encode_or_load(
        encoder, valid_df, "validation", batch_size
    )
    test_embeddings = encode_or_load(
        encoder, test_df, "test", batch_size
    )

    embedding_dim = int(train_embeddings.shape[1])
    print(f"\nEmbedding 维度：{embedding_dim}")

    # Model 1: MiniLM only
    minilm_model, minilm_converged, minilm_iterations = train_logistic(
        train_embeddings, y_train, "MiniLM-only Logistic Regression"
    )

    (
        minilm_valid_metrics,
        minilm_test_metrics,
        minilm_threshold,
        minilm_valid_prob,
        minilm_test_prob,
    ) = evaluate_model(
        "MiniLM-only Logistic Regression",
        minilm_model,
        valid_embeddings,
        y_valid,
        test_embeddings,
        y_test,
        minilm_converged,
    )

    # Model 2: MiniLM + best metadata
    (
        train_combined,
        valid_combined,
        test_combined,
        metadata_scaler,
    ) = prepare_combined_features(
        train_df,
        valid_df,
        test_df,
        train_embeddings,
        valid_embeddings,
        test_embeddings,
    )

    combined_model, combined_converged, combined_iterations = train_logistic(
        train_combined,
        y_train,
        "MiniLM + Length + voted-up Logistic Regression",
    )

    (
        combined_valid_metrics,
        combined_test_metrics,
        combined_threshold,
        combined_valid_prob,
        combined_test_prob,
    ) = evaluate_model(
        "MiniLM + Length + voted-up Logistic Regression",
        combined_model,
        valid_combined,
        y_valid,
        test_combined,
        y_test,
        combined_converged,
    )

    # 训练集概率只用于构建检索 corpus，不用于汇报模型表现。
    minilm_train_prob = minilm_model.predict_proba(train_embeddings)[:, 1]
    combined_train_prob = combined_model.predict_proba(train_combined)[:, 1]

    for metrics in [
        minilm_valid_metrics,
        minilm_test_metrics,
        combined_valid_metrics,
        combined_test_metrics,
    ]:
        print_metrics(metrics)

    metrics_df = pd.DataFrame(
        [
            minilm_valid_metrics,
            minilm_test_metrics,
            combined_valid_metrics,
            combined_test_metrics,
        ]
    )
    metrics_df.to_csv(
        OUTPUT_DIR / "minilm_model_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_split_predictions(
        train_df, "train", minilm_train_prob, combined_train_prob
    )
    save_split_predictions(
        valid_df, "validation", minilm_valid_prob, combined_valid_prob
    )
    save_split_predictions(
        test_df, "test", minilm_test_prob, combined_test_prob
    )

    joblib.dump(minilm_model, MODEL_DIR / "minilm_only_logistic.joblib")
    joblib.dump(combined_model, MODEL_DIR / "minilm_metadata_logistic.joblib")
    joblib.dump(metadata_scaler, MODEL_DIR / "minilm_metadata_scaler.joblib")

    config = {
        "model_source": model_source,
        "device": device,
        "batch_size": batch_size,
        "embedding_dimension": embedding_dim,
        "normalized_embeddings": True,
        "metadata_features": METADATA_FEATURES,
        "minilm_threshold": minilm_threshold,
        "combined_threshold": combined_threshold,
        "minilm_iterations": minilm_iterations,
        "combined_iterations": combined_iterations,
    }
    with open(
        OUTPUT_DIR / "minilm_configuration.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(config, file, ensure_ascii=False, indent=2)

    print("\n" + "=" * 76)
    print("MiniLM 模型阶段完成")
    print("=" * 76)
    print(f"指标：{OUTPUT_DIR / 'minilm_model_metrics.csv'}")
    print(f"Embeddings：{EMBEDDING_DIR}")
    print(f"模型：{MODEL_DIR}")
    print("\n下一步运行 08_build_semantic_search.py。")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\n程序运行失败：")
        print(repr(error))
        sys.exit(1)
