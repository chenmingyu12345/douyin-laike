"""
文档加载与分块模块
使用 LangChain 加载 docs 文件夹下的所有 txt 和 pdf 文档，
用 RecursiveCharacterTextSplitter 分块，chunk_size=500，chunk_overlap=50。
"""

import os
from typing import List

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# 文档目录路径（相对于项目根目录）
# 项目根目录（当前文件所在目录）
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(PROJECT_ROOT, "docs")


def load_all_documents(docs_dir: str = DOCS_DIR) -> List[Document]:
    """
    加载 docs 目录下所有 txt 和 pdf 文件，返回 Document 列表。

    Args:
        docs_dir: 文档目录路径

    Returns:
        加载后的 LangChain Document 列表
    """
    documents = []

    if not os.path.exists(docs_dir):
        print(f"[警告] 文档目录 {docs_dir} 不存在，将创建空目录。")
        os.makedirs(docs_dir, exist_ok=True)
        return documents

    for filename in os.listdir(docs_dir):
        file_path = os.path.join(docs_dir, filename)
        if not os.path.isfile(file_path):
            continue

        try:
            if filename.lower().endswith(".txt"):
                loader = TextLoader(file_path, encoding="utf-8")
                docs = loader.load()
                print(f"[加载] txt 文件: {filename}，共 {len(docs)} 个文档")
                documents.extend(docs)

            elif filename.lower().endswith(".pdf"):
                loader = PyPDFLoader(file_path)
                docs = loader.load()
                print(f"[加载] pdf 文件: {filename}，共 {len(docs)} 个文档")
                documents.extend(docs)

            else:
                print(f"[跳过] 不支持的文件类型: {filename}")

        except Exception as e:
            print(f"[错误] 加载文件 {filename} 失败: {e}")

    if not documents:
        print("[提示] 未找到任何可加载的 txt 或 pdf 文档。")

    return documents


def split_documents(
    documents: List[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[Document]:
    """
    使用 RecursiveCharacterTextSplitter 将文档分块。

    Args:
        documents: 原始文档列表
        chunk_size: 每个分块的最大字符数
        chunk_overlap: 相邻分块之间的重叠字符数

    Returns:
        分块后的文档列表
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)

    print(f"\n[分块完成] 原始文档数: {len(documents)}，分块后: {len(chunks)}")
    for i, chunk in enumerate(chunks):
        print(f"  Chunk {i+1}: {chunk.page_content[:80]}...（长度: {len(chunk.page_content)}）")

    return chunks


def load_and_split_docs(
    docs_dir: str = DOCS_DIR,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[Document]:
    """
    加载文档并分块的一站式函数。

    Args:
        docs_dir: 文档目录路径
        chunk_size: 分块大小
        chunk_overlap: 重叠大小

    Returns:
        分块后的文档列表
    """
    documents = load_all_documents(docs_dir)
    if not documents:
        print("[错误] 没有文档可加载，请先将 txt/pdf 文件放入 docs 目录。")
        return []
    return split_documents(documents, chunk_size, chunk_overlap)


if __name__ == "__main__":
    # 命令行测试：加载并分块 docs 目录下的文档
    print("=" * 50)
    print("文档加载与分块测试")
    print("=" * 50)
    chunks = load_and_split_docs()
    if chunks:
        print(f"\n总计生成 {len(chunks)} 个文档块，可用于构建向量库。")
    else:
        print("\n未生成任何文档块，请检查 docs 目录。")
