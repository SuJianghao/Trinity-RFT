"""
wiki检索工具。使用前请确保retrieval_server已启动

python -m trinity.common.workflows.search_agent.tools.wiki_search
"""

import time
import json
import random

from trinity.common.workflows.qa_agent.tools import logging
import asyncio
import httpx
from datetime import datetime, timedelta
import requests


logger = logging.getLogger('model_logger')

def post_process(data: dict) -> str:
    """
    抽取检索文档，返回结果
    """
    # 安全取值，避免 KeyError
    results = data.get("result", [])
    if not results:  # 如果是 [] 或 None
        return ""
    
    docs = []
    for item in data["result"][0]:
        docs.append(item["document"]['contents'])
    
    return "\n\n".join(docs)


class WikiSearchAsyncTool:
    BASE_URL = [
        "http://127.0.0.1:8000",
        # "http://127.0.0.1:8001",
        # "http://127.0.0.1:8002",
        # "http://127.0.0.1:8003"
    ]
    RECONNECT_INTERVAL = timedelta(minutes=10)

    def __init__(self):
        self.base_url = random.choice(self.BASE_URL)
        self.last_connect_time = datetime.now()
        print(f"[WikiSearchTool] 初始化 url={self.base_url}")


    def _check_and_reconnect(self):
        """每隔一定时间随机切换 base_url 模拟重连"""
        if datetime.now() - self.last_connect_time > self.RECONNECT_INTERVAL:
            self.base_url = random.choice(self.BASE_URL)
            self.last_connect_time = datetime.now()
            print(f"[WikiSearchTool] 定时重连，新的 URL={self.base_url}")

    def query(self, query: str, topk: int = 3, return_scores: bool = True):
        self._check_and_reconnect()

        payload = {
            "queries": [query],
            "topk": topk,
            "return_scores": return_scores
        }

        max_retry = 5
        for attempt in range(1, max_retry + 1):
            try:
                url = f"{self.base_url}/retrieve"
                resp = requests.post(url, json=payload, timeout=8)
                resp.raise_for_status()
                data = resp.json()
                if isinstance(data.get('result'), list):
                    return post_process(data)

            except Exception as e:
                print(f"{datetime.now()} [Retry {attempt}/{max_retry}] query error: {e}")
                if attempt < max_retry:
                    # 随机切换 URL 并稍微暂停
                    self.base_url = random.choice(self.BASE_URL)
                    print(f"{datetime.now()} [Retry {attempt}] Switching base_url to {self.base_url}")
                    time.sleep(random.uniform(0.5, 1.0))
                else:
                    print(f"{datetime.now()} [Final failure] request error: {e}")

        return "Error: Too many failures in WikiSearchTool."



if __name__ == '__main__':
    wiki_search = WikiSearchAsyncTool()
    query = "what is Python"
    result = asyncio.run(wiki_search.query(query))
    print(result) 


# class WikiSearchAsyncTool:
#     BASE_URL = [
#         "http://127.0.0.1:8000",
#         # "http://127.0.0.1:8001",
#         # "http://127.0.0.1:8002",
#         # "http://127.0.0.1:8003"
#     ]
#     RECONNECT_INTERVAL = timedelta(minutes=10)
#     LIMITS = httpx.Limits(max_keepalive_connections=10, keepalive_expiry=3600.0)

#     def __init__(self):
#         self.base_url = random.choice(self.BASE_URL)
#         self.client = self._create_client()
#         self.last_connect_time = datetime.now()
#         print(f"[WikiSearchAsyncTool] 初始化 url={self.base_url}")

#     def _create_client(self):
#         """统一封装客户端创建，确保带上 limits"""
#         return httpx.AsyncClient(base_url=self.base_url, limits=self.LIMITS)

#     async def _check_and_reconnect(self):
#         if datetime.now() - self.last_connect_time > self.RECONNECT_INTERVAL:
#             try:
#                 await self.client.aclose()
#             except Exception:
#                 pass
#             self.base_url = random.choice(self.BASE_URL)
#             self.client = self._create_client()
#             self.last_connect_time = datetime.now()
#             print(f"[WikiSearchAsyncTool] 定时重连，新的 URL={self.base_url}")

#     async def query(self, query: str, topk: int = 3, return_scores: bool = True):
#         await self._check_and_reconnect()

#         payload = {
#             "queries": [query],
#             "topk": topk,
#             "return_scores": return_scores
#         }

#         max_retry = 5
#         for attempt in range(1, max_retry + 1):
#             try:
#                 resp = await self.client.post("/retrieve", json=payload, timeout=8.0)
#                 resp.raise_for_status()
#                 data = resp.json()
#                 if isinstance(data.get('result'), list):
#                     return post_process(data)

#             except Exception as e:
#                 print(f"{datetime.now()} [Retry {attempt}/{max_retry}] query error: {e}")
#                 # 如果不是最后一次，继续正常重连逻辑
#                 if attempt < max_retry:
#                     self.base_url = random.choice(self.BASE_URL)
#                     print(f"{datetime.now()} [Retry {attempt}] Switching base_url to {self.base_url}")
#                     try:
#                         await self.client.aclose()
#                     except Exception:
#                         pass
#                     self.client = self._create_client()
#                     self.last_connect_time = datetime.now()
#                     await asyncio.sleep(random.uniform(0.5, 1.0))
#                 else:
#                     # 最后一轮尝试同步 requests 兜底
#                     try:
#                         sync_url = f"{self.base_url}/retrieve"
#                         r = requests.post(sync_url, json=payload, timeout=8)
#                         r.raise_for_status()
#                         data = r.json()
#                         if isinstance(data.get('result'), list):
#                             return post_process(data)
#                     except Exception as sync_e:
#                         print(f"{datetime.now()} [Sync fallback] request error: {sync_e}")

#         return "Error: Too many failures in WikiSearchAsyncTool."

#     async def close(self):
#         await self.client.aclose()



# class WikiSearchAsyncTool:
#     BASE_URL = [
#         "http://127.0.0.1:8000",  # GPU0 服务
#         "http://127.0.0.1:8001"   # GPU1 服务
#     ]

#     def __init__(self):
#         # 第一次初始化随机选择一个 URL
#         self.base_url = random.choice(self.BASE_URL)
#         self.client = httpx.AsyncClient(base_url=self.base_url)

#     async def query(self, query: str, topk: int = 3, return_scores: bool = True):
#         payload = {
#             "queries": [query],
#             "topk": topk,
#             "return_scores": return_scores
#         }

#         max_retry = 5  # 重试次数可调
#         for attempt in range(1, max_retry + 1):
#             try:
#                 resp = await self.client.post("/retrieve", json=payload, timeout=8.0)  # 缩短超时
#                 resp.raise_for_status()
#                 data = resp.json()
#                 if isinstance(data.get('result'), list):
#                     return post_process(data)

#             except Exception as e:
#                 logger.warning(f"{datetime.now()}[Retry {attempt}/{max_retry}] query error: {e}")

#                 # 重试时随机切换 URL（防止卡死在一个地址上）
#                 self.base_url = random.choice(self.BASE_URL)
#                 logger.info(f"{datetime.now()}[Retry {attempt}] Switching base_url to {self.base_url}")

#                 # 关闭旧连接并重建 AsyncClient
#                 try:
#                     await self.client.aclose()
#                 except Exception:
#                     pass
#                 self.client = httpx.AsyncClient(base_url=self.base_url)

#                 await asyncio.sleep(random.uniform(0.5, 1.0))  # 稍短的等待

#         return "Error: Too many failures in WikiSearchAsyncTool."

#     async def close(self):
#         await self.client.aclose()

# class WikiSearchAsyncTool:
#     _shared_client: httpx.AsyncClient = None
#     BASE_URL = [
#         "http://127.0.0.1:8000",  # GPU0 服务
#         "http://127.0.0.1:8001"   # GPU1 服务
#     ]
#     def __init__(self):
#         self.base_url = random.choice(self.BASE_URL)
#         if WikiSearchAsyncTool._shared_client is None:
#             WikiSearchAsyncTool._shared_client = httpx.AsyncClient(base_url=self.base_url)
#             print(f'[WikiSearchAsyncTool] 初始化url={self.base_url}')

#     async def query(self, query: str, topk: int = 3, return_scores: bool = True):
#         payload = {
#             "queries": [query],
#             "topk": topk,
#             "return_scores": return_scores
#         }
#         client = WikiSearchAsyncTool._shared_client

#         max_retry = 10
#         for attempt in range(max_retry):
#             try:
#                 resp = await client.post("/retrieve", json=payload, timeout=15.0)
#                 resp.raise_for_status()
#                 data = resp.json()
#                 #print(data)

#                 if isinstance(data.get('result'), list):
#                     return post_process(data)

#             except Exception as e:
#                 print(f"[Retry {attempt+1}/{max_retry}] WikiSearchAsyncTool error for query '{query}': {e}")
#                 await asyncio.sleep(random.uniform(1.0, 2.0))

#         # 如果超过最大重试次数仍然失败
#         return "Error: Tool command not found or invalid format. Please ensure correct formatting."

#     @classmethod
#     async def close_client(cls):
#         if cls._shared_client:
#             await cls._shared_client.aclose()
#             cls._shared_client = None





