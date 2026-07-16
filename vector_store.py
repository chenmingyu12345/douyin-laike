"""
向量数据库模块
使用 TF-IDF + 余弦相似度进行文档检索。

纯 Python 实现，无 FAISS/C++ 依赖，彻底避免中文路径问题。
适合小规模知识库（几百个文档块以内）。
"""

import os
import json
import pickle
from typing import List, Tuple

from dotenv import load_dotenv
from langchain_core.documents import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 加载 .env 环境变量
load_dotenv()

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
VECTOR_STORE_DIR = os.path.join(PROJECT_ROOT, "knowledge_base")

# 持久化文件路径
DOCS_CACHE = os.path.join(VECTOR_STORE_DIR, "docs.json")
TFIDF_CACHE = os.path.join(VECTOR_STORE_DIR, "tfidf_vectorizer.pkl")
MATRIX_CACHE = os.path.join(VECTOR_STORE_DIR, "tfidf_matrix.pkl")


def create_vector_store(
    documents: List[Document],
    save_dir: str = VECTOR_STORE_DIR,
) -> None:
    """
    训练 TF-IDF 模型，将文档向量化，持久化到本地。

    Args:
        documents: 分块后的文档列表
        save_dir: 保存目录
    """
    if not documents:
        raise ValueError("文档列表为空，无法创建向量库")

    print(f"[向量库] 正在训练 TF-IDF 模型，文档块数: {len(documents)}...")

    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    # 提取文本
    texts = [doc.page_content for doc in documents]

    # 训练 TF-IDF
    vectorizer = TfidfVectorizer(
        max_features=1024,
        analyzer="char_wb",
        ngram_range=(2, 4),
    )
    tfidf_matrix = vectorizer.fit_transform(texts)

    # 持久化：文档内容
    docs_data = [
        {
            "content": doc.page_content,
            "metadata": doc.metadata,
        }
        for doc in documents
    ]
    with open(DOCS_CACHE, "w", encoding="utf-8") as f:
        json.dump(docs_data, f, ensure_ascii=False, indent=2)

    # 持久化：TF-IDF 模型
    with open(TFIDF_CACHE, "wb") as f:
        pickle.dump(vectorizer, f)

    # 持久化：TF-IDF 矩阵
    with open(MATRIX_CACHE, "wb") as f:
        pickle.dump(tfidf_matrix, f)

    print(f"[向量库] 向量库已保存到: {save_dir}")
    print(f"  - 文档: {DOCS_CACHE}")
    print(f"  - 模型: {TFIDF_CACHE}")
    print(f"  - 矩阵: {MATRIX_CACHE}")


def similarity_search(
    query: str,
    k: int = 3,
    save_dir: str = VECTOR_STORE_DIR,
) -> List[Tuple[Document, float]]:
    """
    接收问题和 k 值，基于 TF-IDF 余弦相似度返回检索结果。

    Args:
        query: 用户问题
        k: 返回的相似文档数量
        save_dir: 向量库保存目录

    Returns:
        (Document, score) 元组列表，按相似度降序排列
    """
    # 加载缓存
    if not os.path.exists(TFIDF_CACHE):
        raise FileNotFoundError(
            f"TF-IDF 模型不存在: {TFIDF_CACHE}\n"
            "请先运行 vector_store.py 主程序创建向量库。"
        )

    with open(DOCS_CACHE, "r", encoding="utf-8") as f:
        docs_data = json.load(f)

    with open(TFIDF_CACHE, "rb") as f:
        vectorizer = pickle.load(f)

    with open(MATRIX_CACHE, "rb") as f:
        tfidf_matrix = pickle.load(f)

    # 查询向量化
    query_vec = vectorizer.transform([query])

    # 计算余弦相似度
    sims = cosine_similarity(query_vec, tfidf_matrix).flatten()

    # 按相似度排序，取 top-k
    top_indices = sims.argsort()[::-1][:k]

    print(f"[检索] 问题: {query}")
    print(f"[检索] 返回 {len(top_indices)} 条相似结果:")

    results = []
    for rank, idx in enumerate(top_indices):
        score = float(sims[idx])
        doc_data = docs_data[idx]
        doc = Document(
            page_content=doc_data["content"],
            metadata=doc_data["metadata"],
        )
        source = doc.metadata.get("source", "未知来源")
        preview = doc.page_content[:60].replace("\n", " ")
        print(f"  {rank+1}. 来源: {source} | 分数: {score:.4f}")
        print(f"     内容: {preview}...")
        results.append((doc, score))

    return results


if __name__ == "__main__":
    from document_loader import load_and_split_docs

    print("=" * 50)
    print("向量库创建测试")
    print("=" * 50)

    # 1. 加载并分块文档
    chunks = load_and_split_docs()
    if not chunks:
        print("无文档可处理，退出。")
        exit(1)

    # 2. 创建向量库
    create_vector_store(chunks)
    print("[向量库] 向量知识库加载完成！")

    # 3. 测试检索
    print("\n" + "=" * 50)
    print("向量检索测试")
    print("=" * 50)
    test_query = input("请输入测试问题（直接回车跳过）: ").strip()
    if test_query:
        results = similarity_search(test_query, k=3)
        print("\n最终检索结果：")
        for i, (doc, score) in enumerate(results):
            print(f"--- 结果 {i+1}（分数: {score:.4f}）---")
            print(doc.page_content[:200])
            print()
