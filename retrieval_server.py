# -*- coding: utf-8 -*-
"""
Created  by yuming at 2025/05/15 21:06
Copyright (c) 2010-present, ZheJiang Fliggy Co.,Ltd.
Project Name: 
Description: 


curl -X POST "http://127.0.0.1:8000/retrieve"      -H "Content-Type: application/json"      -d '{"queries":["What is Python?", "Who is Elon Musk?"], "topk":3, "return_scores":true}'
"""

# -*- coding: utf-8 -*-
import os
import asyncio
import faiss
import numpy as np
import datasets
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
from bot.whale_embed import WhaleEmbeddingModel


########## 工具函数 ##########
def load_corpus(corpus_path: str):
    return datasets.load_dataset('json', data_files=corpus_path, split="train", num_proc=4)

def load_docs(corpus, doc_idxs):
    return [corpus[int(idx)] for idx in doc_idxs]

def to_numpy_float32(x):
    arr = np.asarray(x, dtype=np.float32)
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


########## 编码器 ##########
class Encoder:
    def __init__(self, model_name):
        self.model_name = model_name
        self.model = WhaleEmbeddingModel(model_name)

    def encode(self, query_list, is_query=True):
        if isinstance(query_list, str):
            query_list = [query_list]
        if "e5" in self.model_name.lower():
            if is_query:
                query_list = [f"query: {q}" for q in query_list]
            else:
                query_list = [f"passage: {q}" for q in query_list]
        if "bge" in self.model_name.lower() and is_query:
            query_list = [f"Represent this sentence for searching relevant passages: {q}" for q in query_list]
        query_emb = self.model.embed_until_success(inputs=query_list)
        return to_numpy_float32(query_emb)


########## FAISS 检索 ##########
class DenseRetriever:
    def __init__(self, index_path, corpus_path, topk, faiss_gpu, model_name):
        self.topk = topk
        print(f"[INFO] Loading FAISS index from {index_path} ...")
        self.index = faiss.read_index(index_path)
        if faiss_gpu:
            co = faiss.GpuMultipleClonerOptions()
            co.useFloat16 = True
            co.shard = True
            self.index = faiss.index_cpu_to_all_gpus(self.index, co=co)
            print("[INFO] FAISS index moved to GPU.")
        self.corpus = load_corpus(corpus_path)
        print("[INFO] Corpus loaded.")
        self.encoder = Encoder(model_name)
        print("[INFO] Encoder loaded and ready.")

    def search_batch(self, queries, topk=None):
        if topk is None:
            topk = self.topk
        query_emb = self.encoder.encode(queries)
        scores, idxs = self.index.search(query_emb, k=topk)
        results_all = [load_docs(self.corpus, idx_list) for idx_list in idxs]
        return results_all, scores.tolist()


########## 异步批量队列 ##########
class RetrievalQueue:
    def __init__(self, retriever, batch_max_size=32, batch_timeout=0.05):
        self.retriever = retriever
        self.batch_max_size = batch_max_size
        self.batch_timeout = batch_timeout
        self.queue = asyncio.Queue()

    async def start_worker(self):
        while True:
            try:
                # 等首个请求
                first_req = await self.queue.get()
                reqs = [first_req]

                start_time = asyncio.get_event_loop().time()

                # 收集更多请求直到超时或 batch 满
                while (asyncio.get_event_loop().time() - start_time) < self.batch_timeout and len(reqs) < self.batch_max_size:
                    try:
                        reqs.append(self.queue.get_nowait())
                    except asyncio.QueueEmpty:
                        await asyncio.sleep(0.001)

                # 解包查询
                queries = [r["query"] for r in reqs]
                topk = reqs[0]["topk"]

                # 批量检索
                results, scores = self.retriever.search_batch(queries, topk)

                # 回填 Future
                for i, r in enumerate(reqs):
                    if i < len(results):
                        r["future"].set_result((results[i], scores[i]))
                    else:
                        r["future"].set_result(([], []))

            except Exception as e:
                for r in reqs:
                    if not r["future"].done():
                        r["future"].set_exception(e)

    async def submit(self, query, topk):
        fut = asyncio.get_event_loop().create_future()
        await self.queue.put({"query": query, "topk": topk, "future": fut})
        return await fut


########## FastAPI ##########
class QueryRequest(BaseModel):
    queries: List[str]
    topk: Optional[int] = None
    return_scores: bool = False

app = FastAPI()
retriever: Optional[DenseRetriever] = None
retrieval_queue: Optional[RetrievalQueue] = None


@app.on_event("startup")
async def startup_event():
    """在每个 worker 启动时加载 GPU 模型和索引"""
    global retriever, retrieval_queue
    print("[Startup] Initializing retriever and queue...")

    # 从环境变量读取参数
    index_path = os.environ.get("INDEX_PATH")
    corpus_path = os.environ.get("CORPUS_PATH")
    model_name = os.environ.get("MODEL_NAME", "e5-base-v2")
    topk = int(os.environ.get("TOPK", 3))
    faiss_gpu = os.environ.get("FAISS_GPU", "false").lower() == "true"

    retriever = DenseRetriever(index_path, corpus_path, topk, faiss_gpu, model_name)
    retrieval_queue = RetrievalQueue(retriever, batch_max_size=int(os.environ.get("BATCH_MAX_SIZE", 256)),
                                     batch_timeout=float(os.environ.get("BATCH_TIMEOUT", 1)))
    asyncio.create_task(retrieval_queue.start_worker())
    print("[Startup] Worker ready.")


@app.post("/retrieve")
async def retrieve_endpoint(request: QueryRequest):
    topk = request.topk or retriever.topk
    results_scores = await asyncio.gather(*[retrieval_queue.submit(q, topk) for q in request.queries])
    resp = []
    for docs, scores in results_scores:
        if request.return_scores:
            resp.append([{"document": d, "score": s} for d, s in zip(docs, scores)])
        else:
            resp.append(docs)
    return {"result": resp}





