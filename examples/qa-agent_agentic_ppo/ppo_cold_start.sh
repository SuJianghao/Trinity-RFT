#!/bin/bash
# bash examples/qa-agent_agentic_ppo/ppo_cold_start.sh


# 每次先重启 Ray 集群
ray stop --force
ray start --head

export PYTHONUNBUFFERED=1 # 避免日志延迟写出
export PYTHONPATH=/home/sujianghao.sjh/general:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export WHALE_API_KEY='Y61TO4SIVM'

export PROJECT="qa-agent_agentic_ppo" # 项目名
DIREC2=ppo_cold_start # 配置文件名
PREFIX='' # 前缀
export MODEL_NAME="qwen3-30b-a3b-instruct-2507" # 模型名
export REWARD="qa_agent_hierarchy_reward_v1" # reward

export NAME=${PREFIX}_${MODEL_NAME}_${REWARD}_${DIREC2}
# export MODEL_PATH=/data/oss_bucket_0/quxian/base_model/${MODEL_NAME}

mkdir -p /home/sujianghao.sjh/notebook/debug_log/${PROJECT}
mkdir -p /home/sujianghao.sjh/notebook/db/${PROJECT}

PYTHONPATH=/home/sujianghao.sjh/general:$PYTHONPATH trinity run \
    --config examples/${PROJECT}/${DIREC2}.yaml \
    2>&1 | tee /home/sujianghao.sjh/notebook/debug_log/${PROJECT}/${NAME}.log
