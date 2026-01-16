"""
针对search agent的0-1 reward, 基于Exact Match实现。

python -m trinity.common.rewards.search_agent_reward.0-1_reward
"""
from typing import List, Dict
from trinity.common.rewards.reward_fn import REWARD_FUNCTIONS, RewardFn
from trinity.common.rewards.search_agent_reward.rule_judge import extract_solution
from trinity.common.rewards.metric.rule_judge import compute_score_em
from scipy.special import expit
import re

    


def final_answer_reward_fn(
    memory: List[dict],
    raw_tool_call_trajectory: List[dict],
    stop_interact: bool,
    task_done: bool,
    reference_answer: List[str]
    ):
    if task_done is False:
        return 0
    else:
        reward = compute_score_em(solution_str=raw_tool_call_trajectory[-1], 
        ground_truth=reference_answer, method='strict', failure_score=0., success_score=1.)
    return reward



@REWARD_FUNCTIONS.register_module("search_agent_0-1_reward")
class SearchAgentExactMatchRewardFn(RewardFn):
    """A reward function that rewards for search task."""

    # DEFAULT_ANSWER_PARSER = simple_answer_parser

    def __init__(
        self,
        threshold: float = 1
        ):

        # self.accuracy_reward = AccuracyReward(answer_parser)
        # self.format_reward = FormatReward(pattern)
        self.threshold = threshold

    def __call__(  # type: ignore
        self,
        memory: List[dict],
        raw_tool_call_trajectory: List[dict],
        stop_interact: bool,
        task_done: bool,
        reference_answer: List[str]
        ):

        reward = final_answer_reward_fn(memory, raw_tool_call_trajectory, stop_interact, task_done, reference_answer)
        reward_dict = {
            'EM reward': reward,
        }
        return reward, reward_dict


if __name__ == "__main__":
    print('================= 测试compute_bleu_en =================')
    pred = "the cat is on the mat"
    refs = [
        "the cat sits on the mat",
        "the cat is on the mat"
    ]

    score = compute_bleu_en(pred, refs)
    print("BLEU score:", score)        # 0~1 之间的值
    print("BLEU score (percent):", score * 100)  # 转成百分比



    # 测试 procedure_reward_fn
    print('================= 测试 procedure_reward_fn =================')
    print("工具调用失败情况:", procedure_reward_fn([], [], True, False))  # 应返回 -1
    print("没有最终答复情况:", procedure_reward_fn([], [], False, False))  # 应返回 0
    print("成功完成任务情况:", procedure_reward_fn([], [], True, True))  # 应返回 1
    #print("无效组合情况:", procedure_reward_fn([], [], False, True))  # 应返回 0
    print()

    # 测试 format_reward_fn
    print('================= 测试 format_reward_fn =================')
    valid_toolcall = ["<reasoning>\nReasoning\n</reasoning>\n<tool_call>\nTool\n</tool_call>", "<reasoning>\nReasoning\n</reasoning>\n<answer>\nAnswer\n</answer>"]
    valid_answer = ["<reasoning>\nReasoning\n</reasoning>\n<tool_call>\nTool\n", "<reasoning>\nReasoning\n</reasoning>\n<answer>\nAnswer\n</answer>"]
    valid_answer1 = ["<reasoning>\nReasoning\n</reasoning>\n<tool_call>\nTool\n</tool_call>", "<reasoning>\nReasoning\n</reasoning>\n<answer>\nAnswer\n"]

    print("有效工具调用格式:", format_reward_fn([], valid_toolcall, False, False))  # 应返回 0.1
    print("有效答案格式:", format_reward_fn([], valid_answer, True, True))  # 应返回 0.1
    print("无效格式:", format_reward_fn([], valid_answer1, False, False))  # 应返回 0
    #print()


    print('================= 测试 final_answer_reward_fn =================')
    raw_traje = ["<reasoning>From the wiki search result, it is clear that the song \"Most Beautiful Girl in the World\" was originally recorded by Charlie Rich in 1973. However, the text also mentions that Chaka Khan and Sinéad O'Connor later recorded a cover version, but the question asks specifically about the original singer. Therefore, the singer of \"Most Beautiful Girl in the World\" is Charlie Rich.</reasoning>\n<answer>Charlie Rich</answer>"]
    reference = [
          "Charlie Rich",
          "Rich"
     ]
    print(final_answer_reward_fn([], raw_traje, True, True, reference))

    raw_traje = ["<reasoning>From the wiki search result, it is clear that the song \"Most Beautiful Girl in the World\" was originally recorded by Charlie Rich in 1973. However, the text also mentions that Chaka Khan and Sinéad O'Connor later recorded a cover version, but the question asks specifically about the original singer. Therefore, the singer of \"Most Beautiful Girl in the World\" is Charlie Rich.</reasoning>\n<answer>Rich</answer>"]
    reference = [
          "Rich"
     ]
    print(final_answer_reward_fn([], raw_traje, True, True, reference))


    raw_traje = ["<reasoning>From the wiki search result, it is clear that the song \"Most Beautiful Girl in the World\" was originally recorded by Charlie Rich in 1973. However, the text also mentions that Chaka Khan and Sinéad O'Connor later recorded a cover version, but the question asks specifically about the original singer. Therefore, the singer of \"Most Beautiful Girl in the World\" is Charlie Rich.</reasoning>\n<answer>for eve q us a b</answer>"]
    reference = [
          "for eve q us a b"
     ]
    print(final_answer_reward_fn([], raw_traje, True, True, reference))