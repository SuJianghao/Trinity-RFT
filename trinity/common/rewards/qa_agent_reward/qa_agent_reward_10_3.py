"""
12月1日之前的reward，也就是对应workflow10-3版本的reward
"""

from typing import List, Dict, Union
from trinity.common.rewards.reward_fn import REWARD_FUNCTIONS, RewardFn
from trinity.common.rewards.qa_agent_reward.rule_judge import compute_bleu_zh, rule_judge_url, rule_judge_forbidden, is_clarify
from trinity.common.rewards.qa_agent_reward.llm_judge import llm_judge_huanjue, bd_data_judge
from trinity.common.rewards.qa_agent_reward.utils import get_query_from_msg_list, get_all_knowledge_block, build_conv, get_image, get_clarify
from trinity.common.rewards.qa_agent_reward.config import DEFAULT_ANSWERS_BY_ROLEPLAY
from scipy.special import expit
import re
from trinity.public_scr.utils import get_mode


# TOOLCALL_FORMAT_PATTERN = r".*?<reasoning>.*?</reasoning>\s*<tool_call>.*?</tool_call>\s*$"
# ANSWER_FORMAT_PATTERN = r".*?<reasoning>.*?</reasoning>\s*<answer>.*?</answer>\s*$"
TOOLCALL_ONLY_PATTERN = r"^\s*<tool_call>.*?</tool_call>\s*$"
MODEL_NAME = 'Qwen3-235B-A22B-Instruct-2507'
TEMPERATURE = 1
TOP_P = 1
QPS = 3


def get_trajectory(memory: List) -> List:
    """
    获得模型生成的List(Dict)
    """
    trajectory = []
    for msg in reversed(memory):
        if msg['role'] == 'user':
            break
        trajectory.append(msg)
    return list(reversed(trajectory))



def procedure_reward_fn(
    memory: List[dict],
    raw_tool_call_trajectory: List[str],
    stop_interact: bool,
    task_done: bool,
    query_category: str
    ):
    trajectory = get_trajectory(memory)
    if stop_interact is True and task_done is False: # 工具调用失败、不合理输出
        return -1

    elif stop_interact is False and task_done is False: # 没有最终答复,酌情给分
        if query_category == '多模态提问':
            if 'tool_calls' in trajectory[0] and trajectory[0]['tool_calls'][0]['function']['name'] == 'image_understanding': # 首次工具调用必须是图片理解
                for msg in trajectory: # 必须有知识库检索
                    if 'tool_calls' in msg and msg['tool_calls'][0]['function']['name'] == 'kb_search':
                        return -0.5
        else:
            if 'tool_calls' in trajectory[0] and trajectory[0]['tool_calls'][0]['function']['name'] == 'kb_search': # 首次工具调用必须是知识库检索
                return -0.5

    elif stop_interact is True and task_done is True: # 工具调用成功且有最终答复
        if query_category == '多模态提问':
            if 'tool_calls' in trajectory[0] and trajectory[0]['tool_calls'][0]['function']['name'] == 'image_understanding': # 首次工具调用必须是图片理解
                for msg in trajectory: # 必须有知识库检索
                    if 'tool_calls' in msg and msg['tool_calls'][0]['function']['name'] == 'kb_search':
                        return 1
        else:
            if 'tool_calls' in trajectory[0] and trajectory[0]['tool_calls'][0]['function']['name'] == 'kb_search': # 首次工具调用必须是知识库检索
                return 1
    return -1 # 其余情况


def format_reward_fn(
    memory: List[dict],
    raw_tool_call_trajectory: List[str],
    stop_interact: bool,
    task_done: bool
    ):
    total = len(raw_tool_call_trajectory)
    if total == 0:
        return 0.0
    cnt = 0
    for response in raw_tool_call_trajectory:
        if not re.match(TOOLCALL_ONLY_PATTERN, response, re.DOTALL | re.MULTILINE):
                continue
        else:
            cnt += 1
    return 0.1 * (cnt / total)


def kb_search_reward_fn(
    memory: List[dict],
    raw_tool_call_trajectory: List[str],
    stop_interact: bool,
    task_done: bool,
    query_category: str
    ):
    """
    kb_search奖励函数，根据query类别对调用次数进行reward.
    """
    kb_search_cnt_reward = 0
    kb_search_cnt = 0

    for response_text in raw_tool_call_trajectory:
        if 'kb_search' in response_text:
            kb_search_cnt += 1
    
    if query_category == '复杂提问' and kb_search_cnt <= 3:
        kb_search_cnt_reward = kb_search_cnt * 0.1
    # elif kb_search_cnt <= 2:
    #     kb_search_cnt_reward = kb_search_cnt * 0.1
    
    return kb_search_cnt_reward


def action_reward_fn(
    memory: List[dict],
    raw_tool_call_trajectory: List[str],
    stop_interact: bool,
    task_done: bool,
    reference_answer: List[str],
    query_category: str,
    role: str,
    scene: str
    ):
    """
    action reward
    """
    doudi_threshold = 0.5
    doudi_huashu = DEFAULT_ANSWERS_BY_ROLEPLAY[role][scene]
    doudi_bleu = compute_bleu_zh(prediction = memory[-1]['content'], references = [doudi_huashu])
    if is_clarify(memory):
        # 进入澄清分支
        if query_category == '模糊提问':
            return 1, 'vague'

    elif doudi_bleu >= doudi_threshold:
        # 进入兜底分支
        if query_category == '兜底提问':
            return 1, 'doudi'
    
    else:
        # 进入回答分支
        if query_category != '模糊提问' and query_category != '兜底提问':
            return 1, 'others'
    
    return 0.4, None



def huanjue_reward_fn(
    memory: List[dict],
    raw_tool_call_trajectory: List[str],
    stop_interact: bool,
    task_done: bool,
    reference_answer: List[str],
    query_category: str,
    role: str,
    scene: str,
    action_category: Union[str, None]
    ):
    N = 3
    score = {
      '好': 1,
      '差': 0
    }
    
    predict_answer = memory[-1]['content']
    if action_category == 'vague':
        reference = get_clarify(memory)
        bleu_reward = compute_bleu_zh(predict_answer, [reference])
        reward_dict = {
            '幻觉llm judge': bleu_reward
        }
        return bleu_reward, reward_dict
    
    elif action_category == 'doudi':
        reference = DEFAULT_ANSWERS_BY_ROLEPLAY[role][scene]
        bleu_reward = compute_bleu_zh(predict_answer, [reference])
        reward_dict = {
            '幻觉llm judge': bleu_reward
        }
        return bleu_reward, reward_dict
    
    elif action_category == 'others':
        judge_ans = llm_judge_huanjue(msg_list=memory, query_category=query_category, role=role, scene=scene, 
        allowed_grades=list(score.keys()), n=N, model_name=MODEL_NAME, qps=QPS, temperature=TEMPERATURE, top_p=TOP_P)
        fz = 0
        fm = len(judge_ans)
        # ans_list = []
        for item in judge_ans:
            fz += score[item]
            # fz += score[item['结果']] * item['prob']
            # fm += item['prob']
            # ans_list.append(item['结果'])
        
        # dense_reward = expit(fz / fm)
        dense_reward = fz / fm
        sparse_ans = score[get_mode(judge_ans)]

        reward_dict = {
            '幻觉llm judge': sparse_ans
        }
        return dense_reward, reward_dict

    # 不符合以上三种类型
    return 0.0, {}



def ref_answer_reward_fn(
    memory: List[dict],
    raw_tool_call_trajectory: List[str],
    stop_interact: bool,
    task_done: bool,
    reference_answer: str,
    query_category: str,
    role: str,
    scene: str,
    action_category: Union[str, None]
    ):
    N = 4
    score = {
        '好': 1, 
        '中': 0.5, 
        '差': 0
    }
    predict_answer = memory[-1]['content']
    if action_category == 'doudi':
        reference = DEFAULT_ANSWERS_BY_ROLEPLAY[role][scene]
        ref_ans_reward = compute_bleu_zh(predict_answer, [reference])

    elif action_category == 'vague':
        reference = get_clarify(memory)
        ref_ans_reward = compute_bleu_zh(predict_answer, [reference])
    
    elif action_category == 'others':
        if reference_answer.strip(): # 参考答案非空
            judge_ans = bd_data_judge(msg_list=memory, bd_prefer=reference_answer, allowed_grades=list(score.keys()),
            n=N, model_name=MODEL_NAME, qps=QPS, temperature=TEMPERATURE, top_p=TOP_P)
            fz = 0
            fm = len(judge_ans)
            # ans_list = []
            for item in judge_ans:
                fz += score[item]
            ref_ans_reward = fz / fm
        else:
            ref_ans_reward = score['差']

    reward = ref_ans_reward

    return reward


def final_answer_reward_fn(
    memory: List[dict],
    raw_tool_call_trajectory: List[str],
    stop_interact: bool,
    task_done: bool,
    reference_answer: List[str],
    query_category: str,
    role: str,
    scene: str,
    action_category: Union[str, None]
    ):

    url_reward = rule_judge_url(memory)
    forbidden_reward = rule_judge_forbidden(memory)
    huanjue_reward, huanjue_reward_dict= huanjue_reward_fn(memory=memory, raw_tool_call_trajectory=raw_tool_call_trajectory,
    stop_interact=stop_interact, task_done=task_done, reference_answer=reference_answer,
    query_category=query_category, role=role, scene=scene, action_category=action_category)
    ref_ans_reward = ref_answer_reward_fn(memory=memory, raw_tool_call_trajectory=raw_tool_call_trajectory,
    stop_interact=stop_interact, task_done=task_done, reference_answer=reference_answer,
    query_category=query_category, role=role, scene=scene, action_category=action_category)
    
    reward = url_reward + forbidden_reward + huanjue_reward + ref_ans_reward
    reward_dict = {
        'URL reward': url_reward,
        '禁止话术reward': forbidden_reward,
        '参考答案reward': ref_ans_reward,
        '幻觉reward': huanjue_reward
    }
    reward_dict.update(huanjue_reward_dict)
    return reward, reward_dict



@REWARD_FUNCTIONS.register_module("qa_agent_reward_10-3")
class QaAgentRewardFn10_3(RewardFn):
    """A reward function that rewards for qa task."""

    # DEFAULT_ANSWER_PARSER = simple_answer_parser

    def __init__(
        self,
        threshold1: float = 1,
        threshold2: float = 0.5
    ):
        # self.accuracy_reward = AccuracyReward(answer_parser)
        # self.format_reward = FormatReward(pattern)
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def __call__(  # type: ignore
        self,
        memory: List[dict],
        raw_tool_call_trajectory: List[str],
        stop_interact: bool,
        task_done: bool,
        reference_answer: List[str],
        query_category: str,
        role: str,
        scene: str
    ):
        procedure_reward = procedure_reward_fn(memory, raw_tool_call_trajectory, stop_interact, task_done, query_category)
        format_reward = format_reward_fn(memory, raw_tool_call_trajectory, stop_interact, task_done)
        kb_search_reward = kb_search_reward_fn(memory=memory, raw_tool_call_trajectory=raw_tool_call_trajectory,
        stop_interact=stop_interact, task_done=task_done, query_category=query_category)
        if procedure_reward < self.threshold1:
            reward = procedure_reward + format_reward + kb_search_reward
            reward_dict = {
                '流程reward': procedure_reward,
                '格式reward': format_reward,
                'kb_search reward': kb_search_reward
            }
            return reward, reward_dict
        else:
            action_reward, action_category = action_reward_fn(memory, raw_tool_call_trajectory, 
            stop_interact, task_done, reference_answer, query_category, role, scene)

            if action_reward < self.threshold2:
                reward = procedure_reward + format_reward + kb_search_reward + action_reward
                reward_dict = {
                    '流程reward': procedure_reward,
                    '格式reward': format_reward,
                    'kb_search reward': kb_search_reward,
                    'action reward': action_reward
                }
                return reward, reward_dict
            
            else:
                final_answer_reward, final_reward_dict = final_answer_reward_fn(memory, raw_tool_call_trajectory,
                stop_interact, task_done,
                reference_answer, query_category,
                role, scene, action_category=action_category)
                reward = procedure_reward + format_reward + kb_search_reward + action_reward  + final_answer_reward
                reward_dict = {
                    '流程reward': procedure_reward,
                    '格式reward': format_reward,
                    'kb_search reward': kb_search_reward,
                    'action reward': action_reward,
                    '终答reward': final_answer_reward
                }
                reward_dict.update(final_reward_dict)
                return reward, reward_dict