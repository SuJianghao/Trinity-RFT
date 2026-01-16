#!/bin/bash
# bash examples/qa-agent_agentic_vesper/vesper_cold_start_randomdup_clip.sh
# 注意某些环境变量需要提前手动export

# 每次先重启 Ray 集群
ray stop --force
ray start --head

export PYTHONUNBUFFERED=1 # 避免日志延迟写出
export PYTHONPATH=/home/sujianghao.sjh/general:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export WHALE_API_KEY='Y61TO4SIVM' # TODO
export WHALE_BASE_URL='https://offline-whale-wave.alibaba-inc.com'

# export EVAL_CLIENT='whale'
# export EVAL_MODEL_NAME='Qwen3-235B-A22B-Instruct-2507'
# export EVAL_QPS=1

export alpha=2
export tmp=1

export PROJECT="qa-agent_agentic_vesper"
DIREC2=vesper_cold_start_randomdup_clip
PREFIX=A${alpha}_T${tmp}
export MODEL_NAME="qwen3-30b-a3b-instruct-2507"
export REWARD="qa_agent_hierarchy_reward_v1"

export NAME=${PREFIX}_${MODEL_NAME}_${REWARD}_${DIREC2}

mkdir -p /home/sujianghao.sjh/notebook/debug_log/${PROJECT}
mkdir -p /home/sujianghao.sjh/notebook/db/${PROJECT}

PYTHONPATH=/home/sujianghao.sjh/general:$PYTHONPATH trinity run --config examples/${PROJECT}/${DIREC2}.yaml \
    2>&1 | tee /home/sujianghao.sjh/notebook/debug_log/${PROJECT}/${NAME}.log
