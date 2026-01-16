# 问答Agent多步工具调用reward

from typing import List, Dict
from trinity.common.workflows.qa_agent.reward.config import DEFAULT_ANSWERS_BY_ROLEPLAY
from trinity.common.workflows.qa_agent.reward.rule_judge import is_all_kb_search_empty, is_doudi, is_clarify, doudi_answer_reward, clarify_answer_reward, rule_judge_forbidden, rule_judge_url
from trinity.common.workflows.qa_agent.reward.llm_judge import is_tool_info_can_answer, bd_data_judge, llm_judge_huanjue
from trinity.common.workflows.qa_agent.utils import predict_preprocess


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



def action_check(mode: str, memory: List, done: bool, query_category: str, n: int) -> float:
    # 检查最终答复的action是否正确
    # 0表示错误，1表示正确
    if mode == 'doudi':
        if is_all_kb_search_empty(memory): # 所有知识检索为空
            return 1
        elif is_tool_info_can_answer(msg_list=memory, n=n) == '否': # 工具信息不能回答
            return 1
        else:
            return 0.5
    
    elif mode == 'clarify':
        if query_category == '模糊提问':
            return 1
        return 0.5
    
    elif mode == 'answer':
        # 对前两个模式做“单独检查”
        # 澄清
        if query_category == '模糊提问': # 在模糊query时没有澄清
            return 0.7

        # 兜底
        if is_all_kb_search_empty(memory): # 在知识检索为空时给出回答
            return -1
        if is_tool_info_can_answer(msg_list=memory, n=n) == '否': # 工具信息不能回答
            return -0.4
    
        return 1



def doudi_branch_reward(memory: List, done: bool, query_category: str, role: str, scene: str, n: int) -> float: # 兜底分支的reward
    action_reward = action_check(mode='doudi', memory=memory, done=done, query_category=query_category, n=n) # 判断动作是否正确
    if action_reward <= 0:
        reward_dict = {
            'action_reward': action_reward
        }
        return action_reward, reward_dict
    else:
        answer_reward = doudi_answer_reward(memory, done, query_category, role, scene, n)
        reward = action_reward * answer_reward
        reward_dict = {
            'action_reward': action_reward,
            '兜底话术reward': answer_reward,
        }
        return reward, reward_dict


def clarify_branch_reward(memory: List, done: bool, query_category: str, n: int) -> float: # 澄清分支的reward
    action_reward = action_check(mode='clarify', memory=memory, done=done, query_category=query_category, n=n)
    if action_reward <= 0:
        reward_dict = {
            'action_reward': action_reward
        }
        return action_reward, reward_dict
    else:
        answer_reward = clarify_answer_reward(memory, done, query_category, n)
        reward = action_reward * answer_reward
        reward_dict = {
            'action_reward': action_reward,
            '澄清话术reward': answer_reward,
        }
        return reward, reward_dict


def true_answer_reward(memory: List, done: bool, query_category: str, role: str, scene: str, n: int, bd_prefer: str) -> float:
    weight = { # 权重
        '质量':0.4,
        '幻觉':0.4,
        '禁止话术':0.1,
        '附加url':0.1
    }
    quality_reward_defin = {
        '好': 1,
        '中': 0.5,
        '差': 0
    }
    quality_reward = quality_reward_defin[bd_data_judge(memory, done, query_category, role, scene, n, bd_prefer)]
    huanjue_reward = 1 if llm_judge_huanjue(memory, done, query_category, role, scene, n, bd_prefer) == '好' else 0
    forbidden_word_reward = rule_judge_forbidden(memory)
    url_reward = rule_judge_url(memory)
    reward = quality_reward * weight['质量'] + huanjue_reward * weight['幻觉'] + forbidden_word_reward * weight['禁止话术'] + url_reward * weight['附加url']
    reward_dict = {
        '知识回答质量reward': quality_reward,
        '幻觉reward': huanjue_reward,
        '禁止话术reward': forbidden_word_reward,
        '附加url_reward': url_reward,
    }
    return reward, reward_dict


def kb_answer_branch_reward(memory: List, done: bool, query_category: str, role: str, scene: str, n: int, bd_prefer: str) -> float: # 回答分支的reward
    action_reward = action_check(mode='answer', memory=memory, done=done, query_category=query_category, n=n)
    if action_reward <= 0:
        reward_dict = {
            'action_reward': action_reward
        }
        return action_reward, reward_dict
    else:
        answer_reward, reward_dict = true_answer_reward(memory, done, query_category, role, scene, n, bd_prefer)
        reward = action_reward * answer_reward
        reward_dict.update({
            'action_reward': action_reward,
            '知识回答reward': answer_reward
        })
        return reward, reward_dict


def procedure_reward(memory: List, done: bool, query_category: str) -> float:
    trajectory = get_trajectory(memory)
    model_predict = predict_preprocess(memory[-1]['content'])
    if done: # 如果有最终答复
        if not model_predict.strip(): # 如果输出为空字符串
            return -1
        
        elif query_category == '多模态提问':
            if 'tool_calls' in trajectory[0] and trajectory[0]['tool_calls'][0]['function']['name'] == 'image_understanding': # 首次工具调用必须是图片理解
                for msg in trajectory: # 必须有知识库检索
                    if 'tool_calls' in msg and msg['tool_calls'][0]['function']['name'] == 'kb_search':
                        return 1
        else:
            if 'tool_calls' in trajectory[0] and trajectory[0]['tool_calls'][0]['function']['name'] == 'kb_search': # 首次工具调用必须是知识库检索
                return 1
    else: # 如果没有最终答复,则根据已有轨迹酌情给分
        if query_category == '多模态提问':
            if 'tool_calls' in trajectory[0] and trajectory[0]['tool_calls'][0]['function']['name'] == 'image_understanding': # 首次工具调用必须是图片理解
                for msg in trajectory: # 必须有知识库检索
                    if 'tool_calls' in msg and msg['tool_calls'][0]['function']['name'] == 'kb_search':
                        return -0.7
        else:
            if 'tool_calls' in trajectory[0] and trajectory[0]['tool_calls'][0]['function']['name'] == 'kb_search': # 首次工具调用必须是知识库检索
                return -0.7
    return -1 # 直接回答但是没有调用图片理解或者知识库检索


def tool_format_reward(memory: List, done: bool, query_category: str, raw_tool_call_trajectory: List) -> float:
    # 工具调用格式reward
    tag_reward = 0.1
    kb_search_cnt_reward = 0
    kb_search_cnt = 0
    for response_text in raw_tool_call_trajectory:
        if '<tool_call>' not in response_text or '</tool_call>' not in response_text:
            tag_reward = 0
            break
    for response_text in raw_tool_call_trajectory:
        if 'kb_search' in response_text:
            kb_search_cnt += 1
    
    if query_category == '复杂提问' and kb_search_cnt <= 3:
        kb_search_cnt_reward = kb_search_cnt * 0.1
    elif kb_search_cnt <= 2:
        kb_search_cnt_reward = kb_search_cnt * 0.1
        
    
    reward_dict = {
        '工具标签包裹reward': tag_reward,
        '知识库检索次数reward': kb_search_cnt_reward
    }
    reward = tag_reward + kb_search_cnt_reward
    return reward, reward_dict



def final_answer_reward(memory: List, done: bool, query_category: str, role: str, scene: str, n: int, bd_prefer: str) -> float:
    # 最终答复reward
    if is_clarify(memory): # 进入澄清分支
        return clarify_branch_reward(memory, done, query_category, n)

    elif is_doudi(memory): # 进入兜底分支
        return doudi_branch_reward(memory, done, query_category, role, scene, n)
    
    else: # 进入回答分支
        return kb_answer_branch_reward(memory, done, query_category, role, scene, n, bd_prefer)




def qa_agent_multi_step_reward(memory: List, done: bool, query_category: str, raw_tool_call_trajectory: List, role: str, scene: str, n: int, bd_prefer: str) -> float:
    alpha = procedure_reward(memory, done, query_category)
    if alpha <= 0: # 如果流程reward<=0
        reward_dict = {
            '流程reward': alpha
        }
        return alpha, reward_dict # 返回0分
    else:
        beta, reward_beta_dict = tool_format_reward(memory, done, query_category, raw_tool_call_trajectory)
        gamma, reward_gamma_dict =  final_answer_reward(memory, done, query_category, role, scene, n, bd_prefer)
        reward = alpha * (beta + gamma)
        reward_dict = {**reward_beta_dict, **reward_gamma_dict}
        reward_dict.update({
            '流程reward': alpha,
        })
        return reward, reward_dict