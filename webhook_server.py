"""
FastAPI Webhook 服务
接收抖音来客的消息推送，处理验证和消息事件。
"""

import json
import logging
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse

from rag_qa import ask

# 加载 .env 环境变量
load_dotenv()

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="抖音来客 AI 客服 Webhook",
    description="接收抖音来客消息推送，调用 RAG 问答引擎回复用户。",
    version="1.0.0",
)


@app.get("/health")
async def health_check():
    """健康检查接口。"""
    return {"status": "ok", "service": "抖音来客AI客服"}


@app.post("/webhook")
async def webhook_handler(request: Request):
    """
    抖音来客 Webhook 回调接口。

    处理两种请求：
    1. verify_webhook：验证回调地址，返回 challenge
    2. im_receive_msg：接收用户消息，调用 RAG 生成回答
    """
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="请求体不是有效的 JSON")

    event_type = body.get("event", body.get("Event", ""))

    logger.info(f"收到 Webhook 事件: {event_type}")
    logger.debug(f"请求体: {json.dumps(body, ensure_ascii=False, indent=2)}")

    # 处理 Webhook 验证请求
    if event_type == "verify_webhook":
        challenge = body.get("challenge", "")
        logger.info(f"Webhook 验证请求，challenge: {challenge}")
        return JSONResponse(content={"challenge": challenge})

    # 处理用户消息事件
    if event_type == "im_receive_msg":
        return await _handle_im_message(body)

    # 其他事件类型，返回空响应
    logger.info(f"未处理的事件类型: {event_type}")
    return JSONResponse(content={"code": 0, "msg": "ok"})


async def _handle_im_message(body: dict) -> JSONResponse:
    """
    处理 im_receive_msg 事件。

    解析用户消息内容，调用 rag_qa.ask 生成回答。

    Args:
        body: 抖音来客推送的 JSON 消息体

    Returns:
        包含 AI 回答内容的 JSON 响应
    """
    try:
        # 尝试多种可能的消息字段路径解析用户消息
        user_message = ""

        # 路径1: content.message.content
        content = body.get("content", {})
        if isinstance(content, dict):
            msg = content.get("message", {})
            if isinstance(msg, dict):
                user_message = msg.get("content", "")
            elif isinstance(msg, str):
                user_message = msg

        # 路径2: 直接在顶层
        if not user_message:
            user_message = body.get("msg", body.get("message", body.get("text", "")))

        logger.info(f"用户消息: {user_message}")

        if not user_message or not user_message.strip():
            return JSONResponse(content={"code": 0, "msg": "empty message"})

        # 调用 RAG 问答
        result = ask(user_message)
        ai_answer = result["answer"]
        sources = result.get("sources", [])

        logger.info(f"AI 回答: {ai_answer[:100]}...")
        if sources:
            logger.info(f"参考来源: {[s['source'] for s in sources]}")

        return JSONResponse(content={
            "code": 0,
            "msg": "ok",
            "data": {
                "reply": ai_answer,
                "sources": [s["source"] for s in sources],
            },
        })

    except Exception as e:
        logger.error(f"处理消息时发生错误: {e}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"code": -1, "msg": f"处理失败: {str(e)}"},
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
