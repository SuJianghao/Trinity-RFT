#!/bin/bash
# bash examples/qa-agent_agentic_vesper/vesper_warmup_old_data.sh
# 注意某些环境变量需要提前手动export

# 每次先重启 Ray 集群
ray stop --force
ray start --head

export PYTHONUNBUFFERED=1 # 避免日志延迟写出
export PYTHONPATH=/home/sujianghao.sjh/general:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export WHALE_API_KEY='XLLW6YYZQP' # TODO
# export EVAL_CLIENT='whale'
# export EVAL_MODEL_NAME='Qwen3-235B-A22B-Instruct-2507'
# export EVAL_QPS=1

export PROJECT="qa-agent_agentic_vesper"
DIREC2=vesper_warmup_old_data
PREFIX=''
export MODEL_NAME="qwen3-30b-a3b-instruct-2507"
export REWARD="rw10-3-v1_bugfix"
export GLOBAL_STEP=40

export NAME=${PREFIX}_${MODEL_NAME}_${REWARD}_${DIREC2}_${GLOBAL_STEP}

mkdir -p /home/sujianghao.sjh/notebook/debug_log/${PROJECT}
mkdir -p /home/sujianghao.sjh/notebook/db/${PROJECT}

PYTHONPATH=/home/sujianghao.sjh/general:$PYTHONPATH trinity run --config examples/${PROJECT}/${DIREC2}.yaml \
    2>&1 | tee /home/sujianghao.sjh/notebook/debug_log/${PROJECT}/${NAME}.log
