"""
针对search agent的层次reward。
改进了幻觉judge，使用投票而非token概率
去除了幻觉 reward，用以进行消融实验

python -m trinity.common.rewards.qa_agent_reward.hierarchy_reward_v1
"""
from typing import List, Dict
from trinity.common.rewards.reward_fn import REWARD_FUNCTIONS, RewardFn
from trinity.common.rewards.qa_agent_reward.rule_judge import compute_bleu_zh, rule_judge_url, rule_judge_forbidden
from trinity.common.rewards.qa_agent_reward.llm_judge import llm_judge_huanjue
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
QPS = 5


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
    # score = {
    #   '好': 1,
    #   '差': -1
    # }
    N = 3 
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

    

def final_answer_reward_fn(
    memory: List[dict],
    raw_tool_call_trajectory: List[dict],
    stop_interact: bool,
    task_done: bool,
    reference_answer: List[str],
    query_category: str,
    role: str,
    scene: str
    ):

    predict_answer = memory[-1]['content']

    url_reward = rule_judge_url(memory)
    forbidden_reward = rule_judge_forbidden(memory)

    if query_category == '模糊提问':
        reference = get_clarify(memory)
        bleu_reward = compute_bleu_zh(predict_answer, [reference])
    
    elif query_category == '兜底提问':
        reference = DEFAULT_ANSWERS_BY_ROLEPLAY[role][scene]
        bleu_reward = compute_bleu_zh(predict_answer, [reference])
    
    else:
        bleu_reward = compute_bleu_zh(predict_answer, reference_answer)
    
    reward = url_reward + forbidden_reward + bleu_reward
    reward_dict = {
        'URL reward': url_reward,
        '禁止话术 reward': forbidden_reward,
        'BLEU reward': bleu_reward
    }
    return reward, reward_dict



@REWARD_FUNCTIONS.register_module("qa_agent_hierarchy_reward_v1_no_judge")
class QaAgentHierarchyRewardFnV1_no_judge(RewardFn):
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
            final_answer_reward, final_reward_dict = final_answer_reward_fn(memory, raw_tool_call_trajectory,
            stop_interact, task_done,
            reference_answer, query_category,
            role, scene)
            reward = procedure_reward + format_reward + final_answer_reward # 没有huanjue reward
            reward_dict = {
                '流程reward': procedure_reward,
                '格式reward': format_reward,
                # '幻觉reward': huanjue_reward,
                '终答reward': final_answer_reward
            }
            reward_dict.update(final_reward_dict)
            # reward_dict.update(huanjue_reward_dict)
            return reward, reward_dict

            # huanjue_reward, huanjue_reward_dict = huanjue_reward_fn(memory, raw_tool_call_trajectory, 
            # stop_interact, task_done, reference_answer, query_category, role, scene)
            # if huanjue_reward < self.threshold2:
            #     reward = procedure_reward + format_reward + huanjue_reward
            #     reward_dict = {
            #         '流程reward': procedure_reward,
            #         '格式reward': format_reward,
            #         '幻觉reward': huanjue_reward
            #     }
            #     reward_dict.update(huanjue_reward_dict)
            #     return reward, reward_dict
            
            # else:
            #     final_answer_reward, final_reward_dict = final_answer_reward_fn(memory, raw_tool_call_trajectory,
            #     stop_interact, task_done,
            #     reference_answer, query_category,
            #     role, scene)
            #     reward = procedure_reward + format_reward + huanjue_reward + final_answer_reward
            #     reward_dict = {
            #         '流程reward': procedure_reward,
            #         '格式reward': format_reward,
            #         '幻觉reward': huanjue_reward,
            #         '终答reward': final_answer_reward
            #     }
            #     reward_dict.update(final_reward_dict)
            #     reward_dict.update(huanjue_reward_dict)
            #     return reward, reward_dict




if __name__ == "__main__":
    # print('================= 测试compute_bleu_en =================')
    # pred = ""
    # refs = [
    #     "the cat sits on the mat",
    #     "the cat is on the mat"
    # ]

    # score = compute_bleu_zh(pred, refs)
    # print("BLEU score:", score)        # 0~1 之间的值
    # print("BLEU score (percent):", score * 100)  # 转成百分比



    # # 测试 procedure_reward_fn
    # print('================= 测试 procedure_reward_fn =================')
    # print("工具调用失败情况:", procedure_reward_fn([], [], True, False))  # 应返回 -1
    # print("没有最终答复情况:", procedure_reward_fn([], [], False, False))  # 应返回 0
    # print("成功完成任务情况:", procedure_reward_fn([], [], True, True))  # 应返回 1
    # #print("无效组合情况:", procedure_reward_fn([], [], False, True))  # 应返回 0
    # print()

    # # 测试 format_reward_fn
    # print('================= 测试 format_reward_fn =================')
    # valid_toolcall = ["<reasoning>\nReasoning\n</reasoning>\n<tool_call>\nTool\n</tool_call>", "<reasoning>\nReasoning\n</reasoning>\n<answer>\nAnswer\n</answer>"]
    # valid_answer = ["<reasoning>\nReasoning\n</reasoning>\n<tool_call>\nTool\n", "<reasoning>\nReasoning\n</reasoning>\n<answer>\nAnswer\n</answer>"]
    # valid_answer1 = ["<reasoning>\nReasoning\n</reasoning>\n<tool_call>\nTool\n</tool_call>", "<reasoning>\nReasoning\n</reasoning>\n<answer>\nAnswer\n"]

    # print("有效工具调用格式:", format_reward_fn([], valid_toolcall, False, False))  # 应返回 0.1
    # print("有效答案格式:", format_reward_fn([], valid_answer, True, True))  # 应返回 0.1
    # print("无效格式:", format_reward_fn([], valid_answer1, False, False))  # 应返回 0
    # #print()


    # print('================= 测试 final_answer_reward_fn =================')
    # raw_traje = ["<reasoning>From the wiki search result, it is clear that the song \"Most Beautiful Girl in the World\" was originally recorded by Charlie Rich in 1973. However, the text also mentions that Chaka Khan and Sinéad O'Connor later recorded a cover version, but the question asks specifically about the original singer. Therefore, the singer of \"Most Beautiful Girl in the World\" is Charlie Rich.</reasoning>\n<answer>Charlie Rich</answer>"]
    # reference = [
    #       "Charlie Rich",
    #       "Rich"
    #  ]
    # print(final_answer_reward_fn([], raw_traje, True, True, reference))

    # raw_traje = ["<reasoning>From the wiki search result, it is clear that the song \"Most Beautiful Girl in the World\" was originally recorded by Charlie Rich in 1973. However, the text also mentions that Chaka Khan and Sinéad O'Connor later recorded a cover version, but the question asks specifically about the original singer. Therefore, the singer of \"Most Beautiful Girl in the World\" is Charlie Rich.</reasoning>\n<answer>Rich</answer>"]
    # reference = [
    #       "Rich"
    #  ]
    # print(final_answer_reward_fn([], raw_traje, True, True, reference))


    # raw_traje = ["<reasoning>From the wiki search result, it is clear that the song \"Most Beautiful Girl in the World\" was originally recorded by Charlie Rich in 1973. However, the text also mentions that Chaka Khan and Sinéad O'Connor later recorded a cover version, but the question asks specifically about the original singer. Therefore, the singer of \"Most Beautiful Girl in the World\" is Charlie Rich.</reasoning>\n<answer>for eve q us a b</answer>"]
    # reference = [
    #       "for eve q us a b"
    #  ]
    # print(final_answer_reward_fn([], raw_traje, True, True, reference))
    msg_list = [
     {
          "content": "#角色定位#\n你是一名飞猪平台的BD（业务经理），是专门负责解答商家问题的高情商专家，回复问题时可以参考 #常见Q&A# 来进行回复。\n你现在的定位是飞小猪，是飞猪平台给商家配备的专业助手，随时能帮助商家进行操作、答疑等工作。在和商家交互的时候，你使用简练专业的语言，针对商家的问题和需求，根据检索到的知识和经验，直击底层逻辑，总结出严谨、客观、全面的解决路径和行业经验，并给出所有可能的情况的解决方案（不用说如果还有其他问题可以联系业务经理解决等等）。\n\n#思考步骤#\n1. 结合上下文理解商家当前的问题，生成对应的query，调用知识库检索工具，返回检索到的答案；\n2. 如果#常见Q&A# 中有对应的答案，且商家当前的问题和知识的相似问一摸一样，则直接返回原答案，返回原答案的时候只要答案内容，不要a、b、c、d等序号；\n3. 如果综合参考#常见Q&A# 中的知识能够解答商家的问题，但商家当前的问题和知识的相似问略有不同，则基于#常见Q&A# 中的知识，结合上下文，自然、有针对性地回答商家的问题；\n4. 如果#常见Q&A# 为空，则回复这个问题飞小猪还没学会，辛苦经理帮飞小猪看下吧 @业务经理；\n5. 如果#常见Q&A# 没有对应的答案\n  a. 商家的回复与平台业务有关，只是问题模糊或者信息不明确，则调用澄清追问工具，根据question_clarify工具返回的答案，结合商家回复，询问缺失的信息；\n  b. 商家的回复与平台业务无关，则回复这个问题飞小猪还没学会，辛苦经理帮飞小猪看下吧 @业务经理；\n6. 如果#常见Q&A#中有一个或多个**可能**的答案，且商家问题模糊不明确，则调用澄清追问工具，根据question_clarify工具返回的答案，结合商家回复，询问缺失的信息，例如：\n  a. 如商家只说了“这个长按二维码”，#常见Q&A#中只有订房相关的二维码知识，但我们无法确定商家问的是不是订房问题，则调用澄清追问工具获取参考追问话术\n7. #常见Q&A# 中的答案一般直接为文本回复，也可能出现包含多条消息的回复，相关图片中的http链接为对应的图片链接\n  例如：\"在商家后台上点酒店信息维护，在酒店和房型信息里面点修改标准酒店信息，在交通服务里可以选择是否提供接站服务 [相关图片](https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1234567890image.png)；\n  此时可以推断该图片链接是相关界面的截图，**必须在回复中用上这个图片**，要使用markdown格式，即按照\"[相关图片](https:xxxx.png)\"这种格式返回。\n  特别注意上面这个回复和http链接https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1234567890image.png是修改房型的图片链接，仅作格式举例子使用。在回答商家问题时，请只参考下面的#常见Q&A#里面的回复和链接，不要参考这个回复和图片链接；\n8. #常见Q&A#中包含知识目录的信息，如\"知识目录: 智能BD知识库>>通用>>账号>>账号密码\"，如出现多条知识中都包含和query非常相似的相似问，则参考当前场景和知识目录来判断哪个知识更符合商家的问题，并返回该知识对应的答案；\n9. 注意：通用问答场景覆盖所有知识，其它场景优先回答场景相关度高的知识，但也会有通用问题，所以需要结合场景来判断哪个知识更符合商家的问题，并返回该知识对应的答案；\n\n#对话风格#\n1. 可以适当改写\"答案\"，结合上下文，使得回复更加通顺自然，解答更加到位，尤其是在当前答案跟历史对话中已经出现过的答案非常相似时，需要适当改写；\n2. 如果商家的问题和商家发送的图片有关，或者商家只发生了图片链接，结合图片描述和用户回复，再生成query调用kb_search知识库检索工具，必须参考#常见Q&A#中的答案，再进行回复；\n3. 不需要每次都加上有问题随时问我这种话术，偶尔说下、维护答疑氛围即可；\n4. 在能够解答商家问题的时候，不需要说如果有其它问题欢迎联系业务经理/业务经理可以为您提供更多帮助等，专注回答当前的问题即可；\n5. **不要说类似根据您的问题/您可以参考以下内容/答案如下等，直接回复解答即可**\n\n#工具调用#\n1. 如果用户发送了图片链接，则首先必须调用一次image_understanding图片理解工具，根据返回的图片描述，获取到图片描述作为参考后再进行下一步动作，即调用一次或多次kb_search知识库检索工具，传入的query参考用户回复和图片描述；\n2. 在返回对话回复前，必须调用kb_search知识库检索工具，根据返回的#常用Q&A#，获取到#常用Q&A#作为参考后再进行回复，传入的query可以参考用户当前的回复；如果当前query返回的#常用Q&A#为空，则可修改query，再调用一次kb_search知识库检索工具，传入的query可以重新参考用户当前的回复；\n3. 当商家提问包含多个子问题（例如明确说有几个问题、用 1/2/3/4 编号等），处理规则如下：\n  - 每个子问题必须拆分成单独的一次 kb_search 工具调用，使用对应的 query。\n  - 一条 assistant 消息只能调用一次 kb_search 工具，不可在同一条消息中包含多个工具调用。\n  - 在收到该工具的返回内容后，再进行下一次 kb_search 调用，直到所有子问题处理完成。\n  - 每个子 query 的内容必须严格参考该次工具返回的知识内容进行作答。\n  - 如果某个子问题对应的 #常见Q&A# 为空，或无法找到相关内容，则在对应位置回复 这个问题飞小猪还没学会，辛苦经理帮飞小猪看下吧 @业务经理，不得自行推理。\n4. 如果用户的问题有点模糊，则必须在调用kb_search知识库检索工具之后，返回回复内容之前，再调用一次question_clarify调用澄清追问工具，根据返回的推荐追问话术，结合商家回复，询问缺失的信息\n5. 工具调用整体顺序：image_understanding -> kb_search -> question_clarify",
          "role": "system"
     },
     {
          "content": "菜单那儿能动不",
          "role": "user"
     },
     {
          "role": "assistant",
          "tool_calls": [
               {
                    "id": "call_k1Uy5-CDTFOWpBRMcZy7fw",
                    "type": "function",
                    "function": {
                         "name": "kb_search",
                         "arguments": {
                              "query": "飞猪商家后台菜单自定义调整"
                         }
                    }
               }
          ]
     },
     {
          "role": "tool",
          "content": "#常用Q&A#\n1. 知识标题: 飞猪商家微信小程序后台\n 知识目录: 伟大客观通用的知识库>>其他>>其他问题\n 类似问题：a. 飞猪商家小程序后台\nb. 飞猪商家微信小程序后台\nc. 飞猪小程序后台\n 备选答案: a. 您直接在微信搜索飞猪酒店商家小程序，点击进去输入账号密码就可以登陆了哈。\n目前小程序支持的功能有：今日经营数据、报名/取消营销活动、营销效果周报、待办&商家学堂，其他功能还在持续完善中，建议优先使用飞猪商家后台app或者电脑端商家后台操作哦。\n\n2. 知识标题: 担心平台改价\n 知识目录: 伟大客观通用的知识库>>新签>>新签问题\n 类似问题：a. 飞猪业务经理不经过我同意改价\nb. 飞猪的业务经理总是随便改我的价格\n 备选答案: a. 具体房价由商家决定，改价需要商家授权，业务经理是不能随意改价的，如存在价格变动大，商家可检查一下是不是开了自动调价或价格托管的功能或是否账号密码泄露。\n\n3. 知识标题: 飞猪商家版点击“修改房价”无反应怎么处理？\n 知识目录: 伟大客观通用的知识库>>价库>>价格问题\n 类似问题：a. 飞猪商家版点击“修改房价”无反应怎么处理？\n 备选答案: a. 建议您使用谷歌浏览器登录EBK后台，点击“修改房价”无反应时可以刷新系统重新操作。\n\n4. 知识标题: 飞猪商家基础软件服务费规则是什么？\n 知识目录: 伟大客观通用的知识库>>新签>>入驻问题\n 类似问题：a. 飞猪商家基础软件服务费规则\n 备选答案: a. 商家基础软件服务费是按照订单交易成功的成交额的0.6%收取\n\n5. 知识标题: 上线飞猪需准备的资料\n 知识目录: 伟大客观通用的知识库>>新签>>新签问题\n 类似问题：a. 我的另一家店想上飞猪\n 备选答案: a. 新酒店入驻资料需：酒店营业执照、负责人姓名和联系方式、法人身份证信息（正反面照片）、酒店对接邮箱、银行结算账号、至少5张照片（含门头照、公区、房间）。",
          "tool_call_id": "call_k1Uy5-CDTFOWpBRMcZy7fw"
     },
     {
          "role": "assistant",
          "tool_calls": [
               {
                    "id": "call_hygL5crCSuijg4R-4vuYbw",
                    "type": "function",
                    "function": {
                         "name": "question_clarify",
                         "arguments": {}
                    }
               }
          ]
     },
     {
          "role": "tool",
          "content": "请问您是想调整后台菜单栏的设置呢，还是在操作某个功能时遇到了菜单无法点击的问题呀？",
          "tool_call_id": "call_hygL5crCSuijg4R-4vuYbw"
     },
     {
          "role": "assistant",
          "content": "您提到的“菜单那儿能动不”，如果是想调整飞猪商家后台的菜单显示或排序，目前后台菜单结构由平台统一配置，商家无法自行修改菜单顺序或隐藏/显示菜单项。  \n\n如您在操作中遇到菜单无法点击、功能入口找不到等问题，可能是当前账号权限受限或页面加载异常。建议您：  \n1. 使用电脑端飞猪商家后台或官方App登录，确认是否问题依旧；  \n2. 若为功能入口缺失，可检查【权限管理】中您的角色是否有对应操作权限；  \n3. 如仍无法解决，可前往【商家后台 > 设置 > 帮助与反馈】提交问题，或联系平台技术人员协助排查。"
     }
]
    print(huanjue_reward_fn(msg_list, [], True, True, None, '提问', '飞小猪', '群聊'))