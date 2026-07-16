"""
RAG 问答模块
从向量数据库检索相关文档，调用 DeepSeek API 生成回答。
"""

import os
from typing import List, Tuple, Dict, Any

from dotenv import load_dotenv
from openai import OpenAI
from langchain_core.documents import Document

from vector_store import similarity_search, VECTOR_STORE_DIR

# 加载 .env 环境变量
load_dotenv()

# DeepSeek 客户端（兼容 OpenAI SDK）
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    """获取或初始化 OpenAI 客户端（单例）。"""
    global _client
    if _client is None:
        api_key = os.getenv("DEEPSEEK_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
        if not api_key:
            raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量")
        _client = OpenAI(api_key=api_key, base_url=base_url)
    return _client


def build_prompt(user_question: str, retrieved_docs: List[Tuple[Document, float]]) -> str:
    """
    构建发送给 LLM 的提示词，包含检索到的知识库内容。

    Args:
        user_question: 用户原始问题
        retrieved_docs: 检索到的 (Document, score) 列表

    Returns:
        组装好的完整 prompt
    """
    context_parts = []
    for i, (doc, score) in enumerate(retrieved_docs):
        # 获取来源文件名
        source = os.path.basename(doc.metadata.get("source", "未知来源"))
        context_parts.append(
            f"【来源 {i+1} · {source}】（相关度: {score:.2f}）\n{doc.page_content}"
        )

    context_text = "\n\n---\n\n".join(context_parts)

    prompt = f"""你是一个专业的抖音来客商家客服助手，你需要基于以下知识库内容来回答用户的问题。

## 规则
- 仅基于下面提供的知识库内容回答，不要编造信息。
- 如果知识库中没有相关信息，请如实告知用户目前无法回答该问题，建议联系人工客服。
- 回答要简洁、专业、友好。
- 如果用户的问题涉及退款、核销、订单查询等需要操作的事项，在回答中提示用户稍后会有专人处理。

## 知识库内容
{context_text}

## 用户问题
{user_question}

## 回答"""
    return prompt


def ask(question: str, k: int = 3) -> Dict[str, Any]:
    """
    RAG 问答核心函数。

    流程：
    1. 从向量库检索相关文档
    2. 拼接 prompt 调用 DeepSeek API 生成回答
    3. 返回答案和参考来源

    Args:
        question: 用户问题
        k: 检索返回的相似文档数量

    Returns:
        包含 answer 和 sources 的字典
    """
    if not question or not question.strip():
        return {"answer": "请提供您的问题。", "sources": []}

    # Step 1: 检索相关文档
    try:
        retrieved = similarity_search(question.strip(), k=k, save_dir=VECTOR_STORE_DIR)
    except FileNotFoundError as e:
        return {
            "answer": "知识库尚未初始化，请先上传文档并构建向量库。",
            "sources": [],
        }
    except Exception as e:
        return {
            "answer": f"检索知识库时发生错误: {str(e)}",
            "sources": [],
        }

    # Step 2: 构建 prompt 并调用 LLM
    prompt = build_prompt(question, retrieved)

    try:
        client = _get_client()
        response = client.chat.completions.create(
            model="deepseek-v4-pro",
            messages=[
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=1000,
        )
        answer = response.choices[0].message.content
    except Exception as e:
        return {
            "answer": f"调用 AI 模型时发生错误: {str(e)}",
            "sources": [],
        }

    # Step 3: 提取参考来源
    seen = set()
    sources = []
    for doc, _ in retrieved:
        source = os.path.basename(doc.metadata.get("source", "未知来源"))
        content_preview = doc.page_content[:100].replace("\n", " ")
        key = (source, content_preview)
        if key not in seen:
            seen.add(key)
            sources.append({"source": source, "preview": content_preview})

    return {
        "answer": answer,
        "sources": sources,
    }


if __name__ == "__main__":
    # 命令行交互测试
    print("=" * 50)
    print("抖音来客 AI 客服 - RAG 问答测试")
    print("输入 'quit' 或 'exit' 退出")
    print("=" * 50)

    while True:
        question = input("\n请输入问题: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            print("再见！")
            break
        if not question:
            continue

        result = ask(question)
        print(f"\n[AI 回答]: {result['answer']}")
        if result.get("sources"):
            print("\n[参考来源]:")
            for src in result["sources"]:
                print(f"  - {src['source']}: {src['preview'][:80]}...")
