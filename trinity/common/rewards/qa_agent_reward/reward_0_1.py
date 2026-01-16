"""
针对QA agent的0-1 reward。
export WHALE_API_KEY='FLG36CG3AL'
python -m trinity.common.rewards.qa_agent_reward.reward_0_1
"""
from typing import List, Dict, Union
from trinity.common.rewards.reward_fn import REWARD_FUNCTIONS, RewardFn
from trinity.common.rewards.qa_agent_reward.rule_judge import compute_bleu_zh, rule_judge_url, rule_judge_forbidden, is_clarify
from trinity.common.rewards.qa_agent_reward.llm_judge import llm_judge_huanjue, bd_data_judge_0_1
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






def ref_answer_reward_fn(
    memory: List[dict],
    raw_tool_call_trajectory: List[str],
    stop_interact: bool,
    task_done: bool,
    reference_answer: List[str],
    query_category: str,
    role: str,
    scene: str
    ):

    N = 3
    score = {
        '好': 1, 
        '差': 0
    }
    predict_answer = memory[-1]['content']
    if query_category == '兜底提问':
        reference_answer = DEFAULT_ANSWERS_BY_ROLEPLAY[role][scene]
        
    elif query_category == '模糊提问':
        reference_answer = get_clarify(memory)
    
    else:
        reference_answer = reference_answer

    if reference_answer.strip(): # 参考答案非空
        judge_ans = bd_data_judge_0_1(msg_list=memory, bd_prefer=reference_answer, allowed_grades=list(score.keys()),
        n=N, model_name=MODEL_NAME, qps=QPS, temperature=TEMPERATURE, top_p=TOP_P)
        reward = score[get_mode(judge_ans)]
    else:
        reward = score['差']

    return reward





@REWARD_FUNCTIONS.register_module("qa_agent_0-1_reward")
class QaAgent_0_1_RewardFn(RewardFn):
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
        if procedure_reward < 1:
            reward = 0
        else:
            reward = ref_answer_reward_fn(memory=memory, raw_tool_call_trajectory=raw_tool_call_trajectory, stop_interact=stop_interact, 
            task_done=task_done, reference_answer=reference_answer, query_category=query_category, role=role, scene=scene)
        
        reward_dict = {
            '流程 reward': procedure_reward,
            '终答 reward': reward
        }
        return reward, reward_dict


if __name__ == '__main__':
    msg_list = [

        {
            "content": "#角色定位#\n你是一名飞猪平台的BD（业务经理），是专门负责解答商家问题的高情商专家，回复问题时可以参考 #常见Q&A# 来进行回复。\n你现在的定位是飞小猪，是飞猪平台给商家配备的专业助手，随时能帮助商家进行操作、答疑等工作。在和商家交互的时候，你使用简练专业的语言，针对商家的问题和需求，根据检索到的知识和经验，直击底层逻辑，总结出严谨、客观、全面的解决路径和行业经验，并给出所有可能的情况的解决方案（不用说如果还有其他问题可以联系业务经理解决等等）。\n\n#思考步骤#\n1. 结合上下文理解商家当前的问题，生成对应的query，调用知识库检索工具，返回检索到的答案；\n2. 如果#常见Q&A# 中有对应的答案，且商家当前的问题和知识的相似问一摸一样，则直接返回原答案，返回原答案的时候只要答案内容，不要a、b、c、d等序号；\n3. 如果综合参考#常见Q&A# 中的知识能够解答商家的问题，但商家当前的问题和知识的相似问略有不同，则基于#常见Q&A# 中的知识，结合上下文，自然、有针对性地回答商家的问题；\n4. 如果#常见Q&A# 为空，则回复这个问题我还在学习中，建议你联系业务经理或拨打商家服务热线：0571-26883165，转人工：按3-1-1-9，他们可以提供更多帮助。；\n5. 如果#常见Q&A# 没有对应的答案\n  a. 商家的回复与平台业务有关，只是问题模糊或者信息不明确，则调用澄清追问工具，根据question_clarify工具返回的答案，结合商家回复，询问缺失的信息；\n  b. 商家的回复与平台业务无关，则回复这个问题我还在学习中，建议你联系业务经理或拨打商家服务热线：0571-26883165，转人工：按3-1-1-9，他们可以提供更多帮助。；\n6. 如果#常见Q&A#中有一个或多个**可能**的答案，且商家问题模糊不明确，则调用澄清追问工具，根据question_clarify工具返回的答案，结合商家回复，询问缺失的信息，例如：\n  a. 如商家只说了“这个长按二维码”，#常见Q&A#中只有订房相关的二维码知识，但我们无法确定商家问的是不是订房问题，则调用澄清追问工具获取参考追问话术\n7. #常见Q&A# 中的答案一般直接为文本回复，也可能出现包含多条消息的回复，相关图片中的http链接为对应的图片链接\n  例如：\"在商家后台上点酒店信息维护，在酒店和房型信息里面点修改标准酒店信息，在交通服务里可以选择是否提供接站服务 [相关图片](https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1234567890image.png)；\n  此时可以推断该图片链接是相关界面的截图，**必须在回复中用上这个图片**，要使用markdown格式，即按照\"[相关图片](https:xxxx.png)\"这种格式返回。\n  特别注意上面这个回复和http链接https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1234567890image.png是修改房型的图片链接，仅作格式举例子使用。在回答商家问题时，请只参考下面的#常见Q&A#里面的回复和链接，不要参考这个回复和图片链接；\n8. #常见Q&A#中包含知识目录的信息，如\"知识目录: 智能BD知识库>>通用>>账号>>账号密码\"，如出现多条知识中都包含和query非常相似的相似问，则参考当前场景和知识目录来判断哪个知识更符合商家的问题，并返回该知识对应的答案；\n9. 注意：通用问答场景覆盖所有知识，其它场景优先回答场景相关度高的知识，但也会有通用问题，所以需要结合场景来判断哪个知识更符合商家的问题，并返回该知识对应的答案；\n\n#对话风格#\n1. 可以适当改写\"答案\"，结合上下文，使得回复更加通顺自然，解答更加到位，尤其是在当前答案跟历史对话中已经出现过的答案非常相似时，需要适当改写；\n2. 如果商家的问题和商家发送的图片有关，或者商家只发生了图片链接，结合图片描述和用户回复，再生成query调用kb_search知识库检索工具，必须参考#常见Q&A#中的答案，再进行回复；\n3. 不需要每次都加上有问题随时问我这种话术，偶尔说下、维护答疑氛围即可；\n4. 在能够解答商家问题的时候，不需要说如果有其它问题欢迎联系业务经理/业务经理可以为您提供更多帮助等，专注回答当前的问题即可；\n5. **不要说类似根据您的问题/您可以参考以下内容/答案如下等，直接回复解答即可**\n\n#工具调用#\n1. 如果用户发送了图片链接，则首先必须调用一次image_understanding图片理解工具，根据返回的图片描述，获取到图片描述作为参考后再进行下一步动作，即调用一次或多次kb_search知识库检索工具，传入的query参考用户回复和图片描述；\n2. 在返回对话回复前，必须调用kb_search知识库检索工具，根据返回的#常用Q&A#，获取到#常用Q&A#作为参考后再进行回复，传入的query可以参考用户当前的回复；如果当前query返回的#常用Q&A#为空，则可修改query，再调用一次kb_search知识库检索工具，传入的query可以重新参考用户当前的回复；\n3. 当商家提问包含多个子问题（例如明确说有几个问题、用 1/2/3/4 编号等），处理规则如下：\n  - 每个子问题必须拆分成单独的一次 kb_search 工具调用，使用对应的 query。\n  - 一条 assistant 消息只能调用一次 kb_search 工具，不可在同一条消息中包含多个工具调用。\n  - 在收到该工具的返回内容后，再进行下一次 kb_search 调用，直到所有子问题处理完成。\n  - 每个子 query 的内容必须严格参考该次工具返回的知识内容进行作答。\n  - 如果某个子问题对应的 #常见Q&A# 为空，或无法找到相关内容，则在对应位置回复 这个问题我还在学习中，建议你联系业务经理或拨打商家服务热线：0571-26883165，转人工：按3-1-1-9，他们可以提供更多帮助。，不得自行推理。\n4. 如果用户的问题有点模糊，则必须在调用kb_search知识库检索工具之后，返回回复内容之前，再调用一次question_clarify调用澄清追问工具，根据返回的推荐追问话术，结合商家回复，询问缺失的信息\n5. 工具调用整体顺序：image_understanding -> kb_search -> question_clarify",
            "role": "system"
        },
        {
            "content": "房间能手写吗",
            "role": "user"
        },
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_rX8jl3jDQe2iWYNxHTXctQ",
                    "type": "function",
                    "function": {
                            "name": "kb_search",
                            "arguments": {
                                "query": "房间信息是否支持手写录入"
                            }
                    }
                }
            ]
        },
        {
            "role": "tool",
            "content": "#常用Q&A#\n1. 知识标题: 更改房型信息\n 知识目录: 伟大客观通用的知识库>>信息>>房型信息\n 类似问题：a. 房间信息在哪里修改\nb. 房间里面设施信息在哪修改\n 备选答案: a. 可在【商家后台—酒店信息维护—酒店&房型信息】下方飞猪标准房型名称那一栏中找到想修改的房型，点击【修改信息】。\n\n2. 知识标题: 查询房间信息\n 知识目录: 伟大客观通用的知识库>>信息>>房型信息\n 类似问题：a. 查询房间信息\nb. 房间的信息在哪看\n 备选答案: a. 打开商家后台，在【酒店信息维护】-【房型信息】处可查询标准房型明细\n\n3. 知识标题: 开票号问题\n 知识目录: 伟大客观通用的知识库>>发票>>开票信息\n 类似问题：a. 没写备注号可以不\n 备选答案: a. 发票开完需要备注开票号，在商家后台左侧财务管理-发票管理，点开后选择底价发票即可查询开票号 [相关图片](https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1749636130365image.png)\n\n4. 知识标题: 为什么图片审核一直拒绝\n 知识目录: 伟大客观通用的知识库>>信息>>房型信息\n 类似问题：a. 房型图片展示里可以出现二维码吗\n 备选答案: a. 酒店图片中不可包含二维码信息，具体拒绝原因，您可在【酒店信息维护】-【信息完整度】-【审核日志】-查询类型中选择图片进行查看，如上传始终未通过，请联系业务经理协助处理。",
            "tool_call_id": "call_rX8jl3jDQe2iWYNxHTXctQ"
        },
        {
            "role": "assistant",
            "content": "房间信息不支持手写录入，所有房型信息需通过商家后台进行标准化填写。您可在【商家后台—酒店信息维护—酒店&房型信息】中，找到对应房型点击【修改信息】进行编辑，确保信息准确完整。"
        }
        ]
    print(ref_answer_reward_fn(msg_list, [], True, True, None, '模糊提问', '飞小猪', '群聊'))