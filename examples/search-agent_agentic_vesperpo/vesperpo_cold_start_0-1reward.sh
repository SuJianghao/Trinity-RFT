#!/bin/bash
# bash examples/search-agent_agentic_vesperpo/vesperpo_cold_start_0-1reward.sh

# 每次先重启 Ray 集群
ray stop --force
ray start --head

export PYTHONUNBUFFERED=1 # 避免日志延迟写出
export PYTHONPATH=/home/sujianghao.sjh/general:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
export WHALE_API_KEY='Y61TO4SIVM'
export alpha=2
export tmp=1

export PROJECT="search-agent_agentic_vesperpo"
DIREC2=vesperpo_cold_start # 配置文件名
PREFIX=old_prompt-bug_fix2_A${alpha}_T${tmp} # 前缀
export MODEL_NAME="qwen2.5-7b-instruct" # 模型名
export REWARD="search_agent_0-1_reward" # reward

export NAME=${PREFIX}_${MODEL_NAME}_${REWARD}_${DIREC2}
# export MODEL_PATH=/data/oss_bucket_0/quxian/base_model/${MODEL_NAME}

mkdir -p /home/sujianghao.sjh/notebook/debug_log/${PROJECT}
mkdir -p /home/sujianghao.sjh/notebook/db/${PROJECT}

PYTHONPATH=/home/sujianghao.sjh/general:$PYTHONPATH trinity run \
    --config examples/${PROJECT}/${DIREC2}.yaml \
    2>&1 | tee /home/sujianghao.sjh/notebook/debug_log/${PROJECT}/${NAME}.log
