"""
Webhook 测试脚本
模拟抖音来客发送 verify_webhook 请求，验证 Webhook 服务是否正常。
"""

import json

import requests


BASE_URL = "http://localhost:8000"


def test_health():
    """测试健康检查接口。"""
    print("=" * 50)
    print("测试 1: 健康检查 /health")
    print("=" * 50)
    try:
        resp = requests.get(f"{BASE_URL}/health", timeout=5)
        print(f"状态码: {resp.status_code}")
        print(f"响应: {json.dumps(resp.json(), ensure_ascii=False, indent=2)}")
    except requests.ConnectionError:
        print("[错误] 无法连接到服务器，请确保 webhook_server.py 已启动。")
    except Exception as e:
        print(f"[错误] {e}")


def test_verify_webhook():
    """模拟抖音来客发送 verify_webhook 验证请求。"""
    print("\n" + "=" * 50)
    print("测试 2: Webhook 验证 /webhook (verify_webhook)")
    print("=" * 50)

    payload = {
        "event": "verify_webhook",
        "challenge": "test_challenge_12345",
        "app_id": "test_app_001",
    }

    try:
        resp = requests.post(
            f"{BASE_URL}/webhook",
            json=payload,
            timeout=5,
            headers={"Content-Type": "application/json"},
        )
        print(f"状态码: {resp.status_code}")
        print(f"响应: {json.dumps(resp.json(), ensure_ascii=False, indent=2)}")
    except requests.ConnectionError:
        print("[错误] 无法连接到服务器，请确保 webhook_server.py 已启动。")
    except Exception as e:
        print(f"[错误] {e}")


def test_im_receive_msg():
    """模拟用户发送消息。"""
    print("\n" + "=" * 50)
    print("测试 3: 用户消息 /webhook (im_receive_msg)")
    print("=" * 50)

    # 你可以在这里修改测试问题
    test_question = "你们有什么团购套餐？"

    payload = {
        "event": "im_receive_msg",
        "app_id": "test_app_001",
        "content": {
            "message": {
                "content": test_question,
            },
        },
        "from_user_id": "test_user_123",
    }

    print(f"发送问题: {test_question}")

    try:
        resp = requests.post(
            f"{BASE_URL}/webhook",
            json=payload,
            timeout=30,
            headers={"Content-Type": "application/json"},
        )
        print(f"状态码: {resp.status_code}")
        data = resp.json()
        print(f"响应: {json.dumps(data, ensure_ascii=False, indent=2)}")

        if data.get("data", {}).get("reply"):
            print(f"\n[AI 回复]: {data['data']['reply']}")
    except requests.ConnectionError:
        print("[错误] 无法连接到服务器，请确保 webhook_server.py 已启动。")
    except Exception as e:
        print(f"[错误] {e}")


if __name__ == "__main__":
    test_health()
    test_verify_webhook()
    test_im_receive_msg()
