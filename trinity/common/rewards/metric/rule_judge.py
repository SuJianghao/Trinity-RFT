"""
python -m trinity.common.metric.rule_judge
"""

from typing import List, Dict
import re
from trinity.common.rewards.metric.utils import (
    extract_solution,
    normalize_answer,

)


def eval_format(
    memory: List[dict],
    raw_tool_call_trajectory: List[dict],
    stop_interact: bool,
    task_done: bool
    ):
    TOOLCALL_FORMAT_PATTERN = r".*?<reasoning>.*?</reasoning>\s*<tool_call>.*?</tool_call>\s*$"
    ANSWER_FORMAT_PATTERN = r".*?<reasoning>.*?</reasoning>\s*<answer>.*?</answer>\s*$"
    total = len(raw_tool_call_trajectory)
    if total == 0:
        return 0.0
    cnt = 0
    for response in raw_tool_call_trajectory:
        if not (re.match(TOOLCALL_FORMAT_PATTERN, response, re.DOTALL | re.MULTILINE) 
                or re.match(ANSWER_FORMAT_PATTERN, response, re.DOTALL | re.MULTILINE)):
                continue
        else:
            cnt += 1
    return cnt / total


def number_of_rounds(raw_tool_call_trajectory: List[Dict]):
    """
    计算交互轮数
    """
    
    return len(raw_tool_call_trajectory) # 减去system prompt 和 user input




def number_of_tool_call(memory: List[Dict]):
    """
    计算tool call的次数
    """
    cnt = 0
    for item in memory:
        if item['role'] == 'tool':
            cnt += 1
    
    return cnt




def compute_score_em(solution_str, ground_truth, method='strict', failure_score=0., success_score=1.):
    """The scoring function for exact match (EM).

    Args:
        solution_str: the solution text
        ground_truth: the ground truth
        method: the method to extract the solution, choices are 'strict' and 'flexible'
        format_score: the score for the format
        score: the score for the correct answer
    """
    def em_check(prediction, golden_answers): #完全相等才得分
        if isinstance(golden_answers, str):
            golden_answers = [golden_answers]
        normalized_prediction = normalize_answer(prediction)
        score = 0
        for golden_answer in golden_answers:
            golden_answer = normalize_answer(golden_answer)
            if golden_answer == normalized_prediction:
                score = 1
                break
        return score 
    
    def subem_check(prediction, golden_answers): # 只要包含就能给分
        if isinstance(golden_answers, str):
            golden_answers = [golden_answers]
        normalized_prediction = normalize_answer(prediction)
        score = 0
        for golden_answer in golden_answers:
            golden_answer = normalize_answer(golden_answer)
            if golden_answer in normalized_prediction:
                score = 1
                break
        return score
    
    answer = extract_solution(solution_str=solution_str)
    # do_print = random.randint(1, 64) == 1
    
    # if do_print:
    #     print(f"--------------------------------")
    #     print(f"Golden answers: {ground_truth['target']}")
    #     print(f"Extracted answer: {answer}")
    #     print(f"Solution string: {solution_str}")
    
    if answer is None:
        return failure_score
    else:
        if method == 'strict':
            if em_check(answer, ground_truth):
                return success_score
            else:
                return failure_score
        else:
            if subem_check(answer, ground_truth):
                return success_score
            else:
                return failure_score



if __name__ == '__main__':
    print("===== 测试 compute_score_em =====")

    # 严格匹配成功（两个<answer>标签，最后结果正好等于参考答案）
    solution1 = "<answer>wrong</answer> text <answer>The Cat is On THE Mat</answer>"
    ground_truth1 = "the cat is on the mat"
    print("严格匹配成功:",
          compute_score_em(solution1, ground_truth1, method='strict', success_score=1.0, failure_score=0.0))
    # ✅ 期望 1.0

    # 严格匹配失败（两个标签，但最后答案和参考不完全一致）
    solution2 = "<answer>draft</answer> text <answer>The dog is on the mat</answer>"
    ground_truth2 = "the cat is on the mat"
    print("严格匹配失败:",
          compute_score_em(solution2, ground_truth2, method='strict', success_score=1.0, failure_score=0.0))
    # ✅ 期望 0.0

    # 非严格匹配成功（包含参考答案的关键词）
    solution3 = "<answer>draft</answer> more <answer>the cat is on the mat happily</answer>"
    ground_truth3 = "the cat is on the mat"
    print("非严格匹配成功:",
          compute_score_em(solution3, ground_truth3, method='flexible', success_score=1.0, failure_score=0.0))
    # ✅ 期望 1.0

    # 非严格匹配失败（两个标签，但最后答案不包含参考答案的所有词序列）
    solution4 = "<answer>draft</answer> finally <answer>The dog jumped over the fence</answer>"
    ground_truth4 = "the cat is on the mat"
    print("非严格匹配失败:",
          compute_score_em(solution4, ground_truth4, method='flexible', success_score=1.0, failure_score=0.0))
    # ✅ 期望 0.0

    # answer 为 None 的情况（只有一个<answer>标签）
    solution5 = "something <answer>only once"
    ground_truth5 = "only once"
    print("无效提取(返回failure_score):",
          compute_score_em(solution5, ground_truth5, method='strict', success_score=1.0, failure_score=-1.0))
    # ✅ 期望 -1.0（用自定义 failure_score）