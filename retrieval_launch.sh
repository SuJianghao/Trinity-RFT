#!/bin/bash
# bash retrieval_launch.sh
# 使用前请: conda activate /home/sujianghao.sjh/quxian_env/search-r1_retriever
# 无限循环重启服务，保证长时间运行稳定

export PYTHONUNBUFFERED=1
export PYTHONPATH=/home/sujianghao.sjh/general:$PYTHONPATH
export WHALE_API_KEY='XLLW6YYZQP'

# PORT1=8002
# PORT2=8003
# GPU1=4
# GPU2=5

CUR_TIME=$(date +"%m-%d-%H-%M")
file_path=/data/oss_bucket_0/quxian/data/qa_benchmark
index_file=$file_path/e5-idx/e5_Flat.index
corpus_file=$file_path/wiki-corpus/wiki-18.jsonl
retriever_name=e5
model_name=e5-base-v2_quxian
topk=3

export INDEX_PATH=$index_file
export CORPUS_PATH=$corpus_file
export MODEL_NAME=$model_name
export TOPK=$topk
export RETRIEVER_NAME=$retriever_name
export FAISS_GPU=true

LOG_DIR=/home/sujianghao.sjh/notebook/debug_log/retrieval/${CUR_TIME}
mkdir -p "$LOG_DIR"

# 启动 GPU4 服务的循环
while true; do
    echo "[INFO] Starting GPU7 service at $(date)"
    CUDA_VISIBLE_DEVICES=7 uvicorn retrieval_server:app \
        --host 127.0.0.1 \
        --port 8000 \
        --workers 1 \
        --loop uvloop \
        --http httptools \
        --timeout-keep-alive 3600 \
        2>&1 | tee -a "$LOG_DIR/worker_7.log"

    echo "[WARN] GPU7 service crashed at $(date). Restarting in 5 seconds..."
    sleep 5
done &   # 后台运行 GPU6 循环

# # 启动 GPU5 服务的循环
# while true; do
#     echo "[INFO] Starting GPU5 service at $(date)"
#     CUDA_VISIBLE_DEVICES=5 uvicorn retrieval_server:app \
#         --host 127.0.0.1 \
#         --port 8001 \
#         --workers 1 \
#         --loop uvloop \
#         --http httptools \
#         2>&1 | tee -a "$LOG_DIR/worker_5.log"

#     echo "[WARN] GPU5 service crashed at $(date). Restarting in 5 seconds..."
#     sleep 5
# done &   # 后台运行 GPU7 循环

# # 启动 GPU6 服务的循环
# while true; do
#     echo "[INFO] Starting GPU6 service at $(date)"
#     CUDA_VISIBLE_DEVICES=6 uvicorn retrieval_server:app \
#         --host 127.0.0.1 \
#         --port 8002 \
#         --workers 1 \
#         --loop uvloop \
#         --http httptools \
#         2>&1 | tee -a "$LOG_DIR/worker_6.log"

#     echo "[WARN] GPU6 service crashed at $(date). Restarting in 5 seconds..."
#     sleep 5
# done &   # 后台运行 GPU7 循环

# # 启动 GPU7 服务的循环
# while true; do
#     echo "[INFO] Starting GPU7 service at $(date)"
#     CUDA_VISIBLE_DEVICES=7 uvicorn retrieval_server:app \
#         --host 127.0.0.1 \
#         --port 8003 \
#         --workers 1 \
#         --loop uvloop \
#         --http httptools \
#         2>&1 | tee -a "$LOG_DIR/worker_7.log"

#     echo "[WARN] GPU7 service crashed at $(date). Restarting in 5 seconds..."
#     sleep 5
# done &   # 后台运行 GPU7 循环


# 等待两个后台循环任务
wait
