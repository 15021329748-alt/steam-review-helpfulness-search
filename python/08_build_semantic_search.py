from pathlib import Path
import json
import os
import sys

import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer


# ============================================================
# 1. 路径与参数
# ============================================================

# The repository root is the parent directory of the ``python`` folder.
PROJECT_DIR = Path(__file__).resolve().parents[1]
MINILM_OUTPUT_DIR = PROJECT_DIR / "outputs" / "minilm"
EMBEDDING_DIR = PROJECT_DIR / "data" / "embeddings" / "minilm"
SEARCH_DIR = PROJECT_DIR / "semantic_search"

INDEX_PATH = SEARCH_DIR / "steam_reviews_index.faiss"
CORPUS_PATH = SEARCH_DIR / "steam_reviews_corpus.csv.gz"
CONFIG_PATH = MINILM_OUTPUT_DIR / "minilm_configuration.json"

SPLITS = ["train", "validation", "test"]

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

# 最终分数 = (1 - QUALITY_WEIGHT) * 语义相关度 + QUALITY_WEIGHT * 质量概率
DEFAULT_QUALITY_WEIGHT = 0.25

# 先召回更多候选，再按语义+质量重新排序。
DEFAULT_CANDIDATE_K = 200
DEFAULT_TOP_K = 10
MIN_WORD_COUNT = 5


# ============================================================
# 2. 读取模型配置、数据和 Embedding
# ============================================================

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


def create_folder() -> None:
    SEARCH_DIR.mkdir(parents=True, exist_ok=True)


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"没有找到 MiniLM 配置：\n{CONFIG_PATH}\n请先运行 07_minilm_model.py"
        )
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def load_corpus_and_embeddings():
    metadata_parts = []
    embedding_parts = []

    for split in SPLITS:
        metadata_path = MINILM_OUTPUT_DIR / f"{split}_retrieval_metadata.csv.gz"
        embedding_path = EMBEDDING_DIR / f"{split}_embeddings.npy"

        if not metadata_path.exists():
            raise FileNotFoundError(f"缺少：{metadata_path}")
        if not embedding_path.exists():
            raise FileNotFoundError(f"缺少：{embedding_path}")

        metadata = pd.read_csv(metadata_path, compression="gzip", low_memory=False)
        embeddings = np.load(embedding_path).astype(np.float32, copy=False)

        if len(metadata) != embeddings.shape[0]:
            raise ValueError(
                f"{split} metadata 行数 {len(metadata)} 与 embedding 行数 "
                f"{embeddings.shape[0]} 不一致。"
            )

        metadata_parts.append(metadata)
        embedding_parts.append(embeddings)

    corpus = pd.concat(metadata_parts, ignore_index=True)
    embeddings = np.vstack(embedding_parts).astype(np.float32, copy=False)

    # 07 已归一化；这里再归一化一次，避免旧文件或数值误差。
    faiss.normalize_L2(embeddings)

    return corpus, embeddings


# ============================================================
# 3. 构建或读取 FAISS Index
# ============================================================

def build_and_save_index(embeddings: np.ndarray):
    dimension = int(embeddings.shape[1])
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_PATH))
    print(f"FAISS Index 已保存：{INDEX_PATH}")
    print(f"向量数量：{index.ntotal:,}")
    print(f"维度：{dimension}")
    return index


def load_or_build_index(embeddings: np.ndarray):
    if INDEX_PATH.exists():
        index = faiss.read_index(str(INDEX_PATH))
        if index.ntotal != embeddings.shape[0]:
            print("已有 Index 与当前数据行数不一致，重新构建。")
            return build_and_save_index(embeddings)

        print(f"加载已有 FAISS Index：{INDEX_PATH}")
        return index

    return build_and_save_index(embeddings)


# ============================================================
# 4. 检索器
# ============================================================

class SteamReviewSearcher:
    def __init__(
        self,
        encoder: SentenceTransformer,
        index,
        corpus: pd.DataFrame,
    ):
        self.encoder = encoder
        self.index = index
        self.corpus = corpus.reset_index(drop=True)

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        quality_weight: float = DEFAULT_QUALITY_WEIGHT,
        gameid=None,
        min_word_count: int = MIN_WORD_COUNT,
    ) -> pd.DataFrame:
        query = str(query).strip()
        if not query:
            raise ValueError("查询文本不能为空。")

        if not 0 <= quality_weight <= 1:
            raise ValueError("quality_weight 必须位于 0 到 1 之间。")

        # 有筛选条件时扩大候选池。
        if gameid is not None:
            candidate_k = max(candidate_k, 2000)

        candidate_k = min(candidate_k, self.index.ntotal)

        query_embedding = self.encoder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        similarities, indices = self.index.search(query_embedding, candidate_k)

        rows = self.corpus.iloc[indices[0]].copy()
        rows["semantic_similarity"] = similarities[0]

        # cosine similarity 理论范围 [-1, 1]，转换到 [0, 1] 后再融合。
        rows["semantic_score_01"] = (
            (rows["semantic_similarity"].clip(-1, 1) + 1.0) / 2.0
        )

        rows["quality_probability"] = pd.to_numeric(
            rows["minilm_metadata_probability"], errors="coerce"
        ).fillna(0.0).clip(0, 1)

        rows = rows[
            pd.to_numeric(rows["review_word_count"], errors="coerce")
            .fillna(0)
            .ge(min_word_count)
        ].copy()

        if gameid is not None:
            rows = rows[rows["gameid"].astype(str) == str(gameid)].copy()

        rows["final_score"] = (
            (1.0 - quality_weight) * rows["semantic_score_01"]
            + quality_weight * rows["quality_probability"]
        )

        rows = rows.sort_values(
            ["final_score", "semantic_similarity"],
            ascending=False,
        ).head(top_k)

        output_columns = [
            "gameid",
            "recommendationid",
            "review",
            "voted_up",
            "review_word_count",
            "semantic_similarity",
            "quality_probability",
            "final_score",
            "split",
        ]
        return rows[output_columns].reset_index(drop=True)


# ============================================================
# 5. 主程序与交互搜索
# ============================================================

def main() -> None:
    create_folder()
    config = load_config()

    corpus, embeddings = load_corpus_and_embeddings()

    # 保存与 FAISS 行号严格对应的 corpus。
    corpus.to_csv(
        CORPUS_PATH,
        index=False,
        compression="gzip",
        encoding="utf-8",
    )
    print(f"Corpus 已保存：{CORPUS_PATH}")
    print(f"评论数量：{len(corpus):,}")

    index = load_or_build_index(embeddings)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_source = choose_model_source()
    model_source_path = Path(model_source)
    encoder = SentenceTransformer(
        model_source,
        device=device,
        local_files_only=model_source_path.exists(),
    )

    searcher = SteamReviewSearcher(
        encoder=encoder,
        index=index,
        corpus=corpus,
    )

    print("\n" + "=" * 76)
    print("Steam 评论语义检索已启动")
    print("=" * 76)
    print("建议使用英文查询。输入 exit 退出。")
    print("示例：")
    print("  Are the NPCs actually intelligent?")
    print("  Does the game have performance problems?")
    print("  Is the combat repetitive?")
    print("  Is this game worth buying?")

    while True:
        query = input("\n请输入查询：").strip()

        if query.lower() in {"exit", "quit", "q"}:
            break

        try:
            results = searcher.search(
                query=query,
                top_k=10,
                candidate_k=200,
                quality_weight=0.25,
                gameid=None,
                min_word_count=5,
            )

            if results.empty:
                print("没有找到满足筛选条件的结果。")
                continue

            for idx, row in results.iterrows():
                print("\n" + "-" * 76)
                print(
                    f"Rank {idx + 1} | Game {row['gameid']} | "
                    f"Semantic {row['semantic_similarity']:.4f} | "
                    f"Quality {row['quality_probability']:.4f} | "
                    f"Final {row['final_score']:.4f}"
                )
                print(str(row["review"])[:1500])

        except Exception as error:
            print(f"检索失败：{error}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\n程序运行失败：")
        print(repr(error))
        sys.exit(1)
