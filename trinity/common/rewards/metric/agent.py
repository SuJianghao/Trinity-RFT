"""
LLM Agent的指标
"""
from typing import List, Dict
from trinity.common.rewards.metric.rule_judge import (
    compute_score_em,
    number_of_rounds,
    number_of_tool_call,
    eval_format
)
from trinity.common.rewards.metric.llm_judge import (
    golden_answer_judge,
    huanjue_judge
)


def behavior_eval_qa_agent(
    memory: List[Dict],
    raw_tool_call_trajectory: List[str],
    stop_interact: bool,
    task_done: bool,
    reference_answer: str,
    query_category: str,
    role: str,
    scene: str
    ) -> Dict[str, float]:
    solution_str = memory[-1].get("content", "")
    return {
        "工具调用次数": number_of_tool_call(memory),
        "参考答案llm judge": golden_answer_judge(memory=memory, raw_tool_call_trajectory=raw_tool_call_trajectory, 
        stop_interact=stop_interact, task_done=task_done, query_category=query_category, golden_answer=reference_answer,
        role=role, scene=scene),
        "幻觉llm judge": huanjue_judge(memory=memory, raw_tool_call_trajectory=raw_tool_call_trajectory, 
        stop_interact=stop_interact, task_done=task_done, query_category=query_category, golden_answer=reference_answer,
        role=role, scene=scene),
        "任务完成": 1 if task_done else 0,
    }

def behavior_train_qa_agent(
    memory: List[Dict],
    raw_tool_call_trajectory: List[Dict],
    stop_interact: bool,
    task_done: bool,
    reference_answer: str,
    query_category: str,
    role: str,
    scene: str
    ) -> Dict[str, float]:
    solution_str = memory[-1].get("content", "")
    return {
        "工具调用次数": number_of_tool_call(memory),
        # "参考答案llm judge": golden_answer_judge(memory=memory, golden_answer=reference_answer, stop_interact=stop_interact, task_done=task_done),
        # "幻觉llm judge": huanjue_judge(msg_list=memory, query_category=query_category, role=role, scene=scene, 
        # stop_interact=stop_interact, task_done=task_done),
        "任务完成": 1 if task_done else 0,
    }


def behavior_eval_search_agent(
    memory: List[Dict],
    raw_tool_call_trajectory: List[Dict],
    stop_interact: bool,
    task_done: bool,
    reference_answer: List[str]
    ) -> Dict[str, float]:
    solution_str = memory[-1].get("content", "")
    return {
        "交互轮数": number_of_rounds(raw_tool_call_trajectory),
        "工具调用次数": number_of_tool_call(memory),
        "严格EM分数": compute_score_em(solution_str=solution_str, ground_truth=reference_answer, method='strict', failure_score=0., success_score=1.),
        "模糊EM分数": compute_score_em(solution_str=solution_str, ground_truth=reference_answer, method='flexible', failure_score=0., success_score=1.),
        "任务完成": 1 if task_done else 0,
        "格式准确": eval_format(memory, raw_tool_call_trajectory, stop_interact, task_done)
    }



            





