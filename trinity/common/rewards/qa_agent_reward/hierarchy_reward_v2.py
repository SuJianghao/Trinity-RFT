"""
针对search agent的层次reward。
改进了幻觉judge，使用投票而非token概率
采用参考答案judge而非BLEU

python -m trinity.common.rewards.search_agent_reward.hierarchy_reward
"""
from typing import List, Dict
from trinity.common.rewards.reward_fn import REWARD_FUNCTIONS, RewardFn
from trinity.common.rewards.qa_agent_reward.rule_judge import compute_bleu_zh, rule_judge_url, rule_judge_forbidden
from trinity.common.rewards.qa_agent_reward.llm_judge import llm_judge_huanjue, bd_data_judge
from trinity.common.rewards.qa_agent_reward.utils import get_query_from_msg_list, get_all_knowledge_block, build_conv, get_image, get_clarify
from trinity.common.rewards.qa_agent_reward.config import DEFAULT_ANSWERS_BY_ROLEPLAY
from scipy.special import expit
import re
from trinity.public_scr.utils import get_mode


# TOOLCALL_FORMAT_PATTERN = r".*?<reasoning>.*?</reasoning>\s*<tool_call>.*?</tool_call>\s*$"
# ANSWER_FORMAT_PATTERN = r".*?<reasoning>.*?</reasoning>\s*<answer>.*?</answer>\s*$"
TOOLCALL_ONLY_PATTERN = r"^\s*<tool_call>.*?</tool_call>\s*$"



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
    raw_tool_call_trajectory: List[dict],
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


def huanjue_reward_fn(
    memory: List[dict],
    raw_tool_call_trajectory: List[dict],
    stop_interact: bool,
    task_done: bool,
    reference_answer: List[str],
    query_category: str,
    role: str,
    scene: str
    ):
    N = 5
    # score = {
    #   '好': 1,
    #   '差': -1
    # }
    score = {
      '好': 1,
      '差': 0
    }
    predict_answer = memory[-1]['content']

    
    if query_category == '兜底提问':
        reference = DEFAULT_ANSWERS_BY_ROLEPLAY[role][scene]
        bleu_reward = compute_bleu_zh(predict_answer, [reference])
        reward_dict = {
            '幻觉llm judge': bleu_reward
        }
        return bleu_reward, reward_dict

    # elif query_category == '模糊提问':
    #     reference = get_clarify(memory)
    #     bleu_reward = compute_bleu_zh(predict_answer, [reference])
    #     reward_dict = {
    #         '幻觉llm judge': bleu_reward
    #     }
    #     return bleu_reward, reward_dict
    
    else:
        judge_ans = llm_judge_huanjue(msg_list=memory, query_category=query_category, role=role, scene=scene, allowed_grades=list(score.keys()), n=N)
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

    

def final_answer_reward_fn(
    memory: List[dict],
    raw_tool_call_trajectory: List[dict],
    stop_interact: bool,
    task_done: bool,
    reference_answer: str,
    query_category: str,
    role: str,
    scene: str
    ):
    N = 7
    score = {
        '好': 1, 
        '中': 0.5, 
        '差': 0
    }
    predict_answer = memory[-1]['content']

    url_reward = rule_judge_url(memory)
    forbidden_reward = rule_judge_forbidden(memory)

    if query_category == '模糊提问':
        reference = get_clarify(memory)
        ref_ans_reward = compute_bleu_zh(predict_answer, [reference])
    
    elif query_category == '兜底提问':
        reference = DEFAULT_ANSWERS_BY_ROLEPLAY[role][scene]
        ref_ans_reward = compute_bleu_zh(predict_answer, [reference])
    
    else:
        if reference_answer.strip(): # 参考答案非空
            judge_ans = bd_data_judge(msg_list=memory, bd_prefer=reference_answer, allowed_grades=list(score.keys()), n=N)
            fz = 0
            fm = len(judge_ans)
            # ans_list = []
            for item in judge_ans:
                fz += score[item]
            # fz += score[item['结果']] * item['prob']
            # fm += item['prob']
            # ans_list.append(item['结果'])
            
            # dense_reward = expit(fz / fm)
            ref_ans_reward = fz / fm
            # ref_ans_reward = score[get_mode(judge_ans)]
            # reward_dict = {
            #     '参考答案llm judge': sparse_ans
            # }
        else:
            ref_ans_reward = score['差']
    
    reward = url_reward + forbidden_reward + ref_ans_reward
    reward_dict = {
        'URL reward': url_reward,
        '禁止话术 reward': forbidden_reward,
        '参考答案 reward': ref_ans_reward
    }
    return reward, reward_dict



@REWARD_FUNCTIONS.register_module("qa_agent_hierarchy_reward_v2")
class QaAgentHierarchyRewardFnV2(RewardFn):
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
        raw_tool_call_trajectory: List[dict],
        stop_interact: bool,
        task_done: bool,
        reference_answer: List[str],
        query_category: str,
        role: str,
        scene: str
    ):
        procedure_reward = procedure_reward_fn(memory, raw_tool_call_trajectory, stop_interact, task_done, query_category)
        format_reward = format_reward_fn(memory, raw_tool_call_trajectory, stop_interact, task_done)
        if procedure_reward < self.threshold1:
            reward = procedure_reward + format_reward
            reward_dict = {
                '流程reward': procedure_reward,
                '格式reward': format_reward
            }
            return reward, reward_dict
        else:
            huanjue_reward, huanjue_reward_dict = huanjue_reward_fn(memory, raw_tool_call_trajectory, 
            stop_interact, task_done, reference_answer, query_category, role, scene)
            if huanjue_reward < self.threshold2:
                reward = procedure_reward + format_reward + huanjue_reward
                reward_dict = {
                    '流程reward': procedure_reward,
                    '格式reward': format_reward,
                    '幻觉reward': huanjue_reward
                }
                reward_dict.update(huanjue_reward_dict)
                return reward, reward_dict
            
            else:
                final_answer_reward, final_reward_dict = final_answer_reward_fn(memory, raw_tool_call_trajectory,
                stop_interact, task_done,
                reference_answer, query_category,
                role, scene)
                reward = procedure_reward + format_reward + huanjue_reward + final_answer_reward
                reward_dict = {
                    '流程reward': procedure_reward,
                    '格式reward': format_reward,
                    '幻觉reward': huanjue_reward,
                    '终答reward': final_answer_reward
                }
                reward_dict.update(final_reward_dict)
                reward_dict.update(huanjue_reward_dict)
                return reward, reward_dict




if __name__ == "__main__":
    print('================= 测试compute_bleu_en =================')
    pred = ""
    refs = [
        "the cat sits on the mat",
        "the cat is on the mat"
    ]

    score = compute_bleu_zh(pred, refs)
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