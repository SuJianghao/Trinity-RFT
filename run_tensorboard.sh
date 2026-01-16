#!/bin/bash
# bash run_tensorboard.sh

# MULU1=search-agent
# PROJECT=search-agent_agentic_grpo
# NAME=old_prompt-bug_fix2_qwen2.5-7b-instruct_search_agent_0-1_reward_grpo_cold_start

TARGET_PATH=qa-agent/qa-agent_agentic_grpo/_qwen3-30b-a3b-instruct-2507_qa_agent_hierarchy_reward_v1_no_process_grpo_cold_start


# tensorboard --logdir /data/oss_bucket_0/quxian/trinity/${TARGET_PATH}
tensorboard --logdir /data/oss_bucket_0/quxian/trinity/${TARGET_PATH}/monitor/    
# tensorboard --logdir /data/oss_bucket_0/quxian/trinity/${MULU1}/${PROJECT}/${NAME}/monitor/