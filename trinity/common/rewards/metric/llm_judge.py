
from typing import List, Dict
from trinity.common.rewards.qa_agent_reward.llm_judge import (
    bd_data_judge,
    llm_judge_huanjue
)
from trinity.common.rewards.qa_agent_reward.qa_agent_reward_10_3 import procedure_reward_fn
from trinity.public_scr.utils import get_mode
from trinity.common.rewards.qa_agent_reward.config import DEFAULT_ANSWERS_BY_ROLEPLAY
from trinity.common.rewards.qa_agent_reward.utils import get_clarify

MODEL_NAME = 'gpt-4.1'
TEMPERATURE = 1
TOP_P = 1
QPS = 3

def golden_answer_judge(
    memory: List[dict],
    raw_tool_call_trajectory: List[str],
    stop_interact: bool,
    task_done: bool,
    query_category: str,
    golden_answer: str,
    role: str,
    scene: str
):
    N = 4
    score = {
        '好': 1, 
        '中': 0.5, 
        '差': 0
    }
    process_reward = procedure_reward_fn(memory, raw_tool_call_trajectory, stop_interact, task_done, query_category)
    if process_reward < 1:
        judge_ans = '差'
    else:
        if query_category == '模糊提问':
            golden_answer = get_clarify(memory)
        elif query_category == '兜底提问':
            golden_answer = DEFAULT_ANSWERS_BY_ROLEPLAY[role][scene]
        judge_ans = get_mode(bd_data_judge(msg_list=memory, bd_prefer=golden_answer, allowed_grades=list(score.keys()),
        n=N, model_name=MODEL_NAME, qps=QPS, temperature=TEMPERATURE, top_p=TOP_P))
        judge_ans = judge_ans.strip()
    return score[judge_ans]


def huanjue_judge(
    memory: List[dict],
    raw_tool_call_trajectory: List[str],
    stop_interact: bool,
    task_done: bool,
    query_category: str,
    golden_answer: str,
    role: str,
    scene: str
    ):
    process_reward = procedure_reward_fn(memory, raw_tool_call_trajectory, stop_interact, task_done, query_category)
    score = {
        '好': 1, 
        '差': 0
    }
    N = 3
    if process_reward < 1:
        judge_ans = '差'
    else:
        judge_ans = get_mode(llm_judge_huanjue(msg_list=memory, query_category=query_category, role=role, scene=scene, allowed_grades=list(score.keys()),
        n=N, model_name=MODEL_NAME, qps=QPS, temperature=TEMPERATURE, top_p=TOP_P))
        judge_ans = judge_ans.strip()
    return score[judge_ans]