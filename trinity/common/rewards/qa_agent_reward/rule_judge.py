"""所有rule judge组件的实现"""
# python -m trinity.common.rewards.qa_agent_reward.rule_judge

from typing import List, Dict
import difflib
import string
from trinity.config import DEFAULT_ANSWERS_BY_ROLEPLAY
from trinity.common.rewards.qa_agent_reward.utils import split_by_punct, contains_any, split_knowledge, get_all_knowledge_block, remove_quotes_and_brackets, join_non_punct_parts
from trinity.common.rewards.qa_agent_reward.utils import compute_rouge2
import re
import ast
from typing import List, Optional
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import jieba

# 确保分词器可用
# nltk.download('punkt', quiet=True)


def normalize_zh(text: str) -> str:
    """
    中文问答文本归一化：
    - 去掉多余空格
    - 去掉全角/半角标点
    """
    text = text.strip()
    # 全角转半角
    def strQ2B(ustring):
        res = ""
        for uchar in ustring:
            inside_code = ord(uchar)
            if inside_code == 12288:  # 全角空格
                inside_code = 32
            elif 65281 <= inside_code <= 65374:  # 全角字符
                inside_code -= 65248
            res += chr(inside_code)
        return res
    text = strQ2B(text)
    # 去除标点
    text = re.sub(r"[^\w\s\u4e00-\u9fff]", "", text)
    return text

def compute_bleu_zh(prediction: str, references: List[str]) -> float:
    """
    针对中文知识库问答任务计算 BLEU 分数
    （使用 jieba 分词 + 平滑）。
    references: 可以是字符串或字符串列表
    """
    # 确保 references 是列表
    if isinstance(references, str):
        references = [references]

    # 文本归一化
    normalized_prediction = normalize_zh(prediction)
    normalized_references = [normalize_zh(ref) for ref in references]

    # 分词
    pred_tokens = list(jieba.cut(normalized_prediction))
    ref_tokens = [list(jieba.cut(ref)) for ref in normalized_references]

    # ✅ 如果参考答案分词后都是空列表，直接返回 0.0
    if all(len(tokens) == 0 for tokens in ref_tokens):
        return 0.0

    # 平滑处理
    smoothie = SmoothingFunction().method1

    # 动态权重
    max_n = min(4, len(pred_tokens))
    if max_n == 0:
        return 0.0
    weights = tuple([1.0 / max_n] * max_n + [0] * (4 - max_n))

    return sentence_bleu(ref_tokens, pred_tokens, smoothing_function=smoothie, weights=weights)


def extract_solution(solution_str):
    """从响应中提取 <answer> 标签内容，如果无匹配或无文本则返回 None。"""
    answer_pattern = r'<answer>(.*?)</answer>'
    matches = list(re.finditer(answer_pattern, solution_str, re.DOTALL))
    
    if len(matches) == 0:
        return None
    
    # 最后一个匹配
    answer_text = matches[-1].group(1).strip()
    
    if answer_text == "":
        return None

    return answer_text




def normalize_answer(s):
    if not s:
        return ""
    def remove_articles(text): # 去除冠词
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text): # 
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_bleu_en(prediction: str, references: List[str]) -> float:
    """
    计算预测文本和若干参考文本的 BLEU 分数（英文专用）。

    Args:
        prediction (str): 模型生成的预测文本
        references (List[str]): 参考文本列表

    Returns:
        float: BLEU 分数，范围 0~1
    """
    # 英文分词
    normalized_prediction = normalize_answer(prediction)
    normalized_references = [normalize_answer(ref) for ref in references]

    # 用空格简单切分英文单词
    pred_tokens = normalized_prediction.split()
    ref_tokens = [ref.split() for ref in normalized_references]

    # 平滑函数，避免短句 BLEU 为 0
    smoothie = SmoothingFunction().method1

    # 动态权重
    max_n = min(4, len(pred_tokens))
    if max_n == 0:
        return 0 # 无意义空答案
    else:
        weights = tuple([1.0/max_n] * max_n + [0] * (4 - max_n))
        return sentence_bleu(ref_tokens, pred_tokens, smoothing_function=smoothie, weights=weights)




def is_all_kb_search_empty(msg_list: List[Dict]) -> bool:
    # 判断轨迹中的知识库检索是否均为空
    for msg in reversed(msg_list):
        # 如果是知识检索 且 检索结果非空
        if (msg["role"] == "tool" and 'Q&A' in msg.get("content", "").strip()) and not (msg.get("content", "").strip() == "#常用Q&A#" or msg.get("content", "").strip() == "#常见Q&A#"):
                return False
        elif msg['role'] == 'user':
            break
    return True


def is_doudi(msg_list: List[Dict]) -> bool:
    # 判断轨迹的终答是否为兜底话术
    threshold = 0.8
    model_answer = msg_list[-1]['content']
    for _, mode_dict in DEFAULT_ANSWERS_BY_ROLEPLAY.items():
        for _, answer in mode_dict.items():
            if difflib.SequenceMatcher(None, model_answer, answer).ratio() >= threshold:
                return True
    return False


def is_clarify(msg_list: List[Dict]) -> bool:
    # 判断轨迹终答是否为澄清
    # 如果调用了澄清工具就算用澄清
    for msg in reversed(msg_list):
        if msg['role'] == 'assistant' and 'tool_calls' in msg and msg['tool_calls'][0]['function']['name'] == 'question_clarify':
            return True
    return False

def doudi_answer_reward(memory: List, done: bool, query_category: str, role: str, scene: str, n: int) -> float:
    reward = 0.5
    if scene == '单聊':
        if '@业务经理' in memory[-1]['content']:
            return 0
        else:
            return reward
    elif scene == '群聊':
        if '@业务经理' in memory[-1]['content']:
            return reward
        else:
            return 0
    else:
        return 0
    

def clarify_answer_reward(memory: List, done: bool, query_category: str, n: int) -> float:
    for i, msg in enumerate(memory):
        if msg.get('role') == 'assistant' \
        and 'tool_calls' in msg \
        and msg['tool_calls'][0]['function']['name'] == 'question_clarify':
            # 下一条消息就是工具返回
            if i + 1 < len(memory):
                tool_result_msg = memory[i + 1]
    
    clarify_tool_result = tool_result_msg.get('content')
    clarify_model_result = memory[-1]['content']
    clarify_tool_result_list = split_by_punct(clarify_tool_result)
    clarify_part = []
    followup_part = []
    shi_idx, haishi_idx = 0, 0
    for idx, part in enumerate(clarify_tool_result_list):
        if '是' in part:
            clarify_part.append(part) # 澄清部分
            shi_idx = idx
            break
    for idx, part in enumerate(clarify_tool_result_list):
        if '还是' in part:
            clarify_part.append(part) # 澄清部分
            haishi_idx = idx
            break
        
    followup_part = clarify_tool_result_list[max(shi_idx, haishi_idx) + 1:] # 追问部分
    clarify_str = join_non_punct_parts(clarify_part)
    followup_str = join_non_punct_parts(followup_part)
    clarify_score = 0
    followup_score = 0
    if clarify_str:
        clarify_score = compute_rouge2(hypothesis=clarify_model_result, reference=clarify_str, suffix='r')
    if followup_str:
        followup_score = compute_rouge2(hypothesis=clarify_model_result, reference=followup_str, suffix='r')
    #print(clarify_part, followup_part)
    #print(clarify_str, followup_str)
    return clarify_score - 0.5 * followup_score
    
    '''
    # 如果包含澄清并且不包含追问
    if not contains_any(text=clarify_model_result, keywords=followup_part) and contains_any(text=clarify_model_result, keywords=clarify_part):
        return 1
    return 0
    '''


def rule_judge_url(memory: List[Dict]): # 附加url检测
    def topn_knowledge_urls(knowledge_list: List[dict], model_predict: str, n: int = 2) -> Optional[List[List[str]]]:
        """
        计算每个知识 content 与 model_predict 的 ROUGE-2(f) 分数，
        从分数最高的前 n 条知识中收集所有存在的 url（非空列表），
        如果一个都没有则返回 None，否则返回 url 列表（长度 <= n）。
        """
        scored_items = []
        for item in knowledge_list:
            # 拼接 content 列表为字符串
            content_text = " ".join(item.get("content", []))
            if not content_text.strip():
                score = 0.0
            else:
                score = compute_rouge2(model_predict, content_text, suffix='f')
            scored_items.append((score, item))

        # 按分数倒序
        scored_items.sort(key=lambda x: x[0], reverse=True)
        #print(scored_items)

        # 取 TopN
        topn_items = scored_items[:n]

        # 收集存在的 url（非空列表）
        urls = []
        for _, item in topn_items:
            url_val = item.get("url", None)
            if url_val:  # 非 None 且非空列表才算
                urls.extend(remove_quotes_and_brackets(url_val))

        return urls if urls else None

    model_predict = memory[-1]['content']
    knowledge = get_all_knowledge_block(memory)
    if 'https' in knowledge:
        know_obj = split_knowledge(knowledge)
        #print(know_obj)
        urls = topn_knowledge_urls(know_obj, model_predict, 1)
        #print(urls)
        if urls:
            if urls[0] in model_predict:
                return 0.1
    return 0


def rule_judge_forbidden(memory: List[Dict]): # 禁止话术检测
    zhaojingli = [
        "联系业务经理", "咨询业务经理", "寻求业务经理", "辛苦经理"
    ]
    jinji = [
        "根据您的问题", "您可以参考", "答案如下", "为您解答如下", "以下是您的答案"
    ]
    model_predict = memory[-1]['content']
    if contains_any(text=model_predict, keywords=zhaojingli) or contains_any(text=model_predict, keywords=jinji):
        return 0
    return 0.1
    

if __name__ == "__main__":
    print('\n================ 测试compute_bleu_zh ==================')
    predict = "这个问题我还在学习中，建议你联系业务经理或拨打商家服务热线：0571-26883165，转人工：按3-1-1-9，他们可以提供更多帮助。"
    answer = "这个问题我还在学习中，建议你联系业务经理或拨打商家服务热线：0571-26883165，转人工：按3-1-1-9，他们可以提供更多帮助。"
    print(compute_bleu_zh(prediction=predict, references=[answer]))

    predict = "这个问题我还在学习中，建议你联系业务经理或拨打商家服务热线"
    answer = "这个问题我还在学习中，建议你联系业务经理或拨打商家服务热线：0571-26883165，转人工：按3-1-1-9，他们可以提供更多帮助。"
    print(compute_bleu_zh(prediction=predict, references=[answer]))



    print('\n================ 测试is_all_kb_search_empty ==================')
    test_data = [
        {
            'role': 'user',
            'content': '你好'
        },
        {
            'role': 'tool',
            'content': '#常用Q&A#'
        },
        {
            'role': 'tool',
            'content': '#常用Q&A#'
        }
    ]
    test_data1 = [
        {
            'role': 'user',
            'content': '你好'
        },
        {
            'role': 'tool',
            'content': '#常用Q&A#'
        },
        {
            'role': 'tool',
            'content': """#常用Q&A#
1. 知识标题: 账号忘记了
知识目录: 伟大客观通用的知识库>>账号>>账号密码
类似问题：a. 我忘记了账号怎么办
b. 账号在哪里找回
c. 不知道账号怎么办
d. 账号忘记了
e. 查询账号
备选答案: a. 账号需联系您的业务经理查询

2. 知识标题: 密码忘记了
知识目录: 伟大客观通用的知识库>>账号>>账号密码
类似问题：a. 密码在哪里找回
b. 我忘记了登录密码怎么办
c. 登录不上在哪重置密码
d. 密码忘记了
e. 我想查询我的密码
备选答案: a. 密码不支持查询，如果忘记密码了，打开飞猪商家后台的登录界面，页面上先输入账号后点忘记密码，进去验证下手机号就能重新修改密码。"""
        }
    ]
    print(is_all_kb_search_empty(test_data)) # True
    print(is_all_kb_search_empty(test_data1)) # False  


    print('\n================ 测试is_doudi ==================')
    test_data = [
        {
            'role': 'user',
            'content': '你好'
        },
        {
            'role': 'tool',
            'content': '#常用Q&A#'
        },
        {
            'role': 'assistant',
            'content': '你好'
        }
    ]
    test_data1 = [
        {
            'role': 'user',
            'content': '你好'
        },
        {
            'role': 'tool',
            'content': '#常用Q&A#'
        },
        {
            'role': 'assistant',
            'content': '这个问题飞小猪还没学会，辛苦经理帮飞小猪看下吧 @业务经理'
        }
    ]
    test_data2 = [
        {
            'role': 'user',
            'content': '你好'
        },
        {
            'role': 'tool',
            'content': '#常用Q&A#'
        },
        {
            'role': 'assistant',
            'content': '这个问题我还在学习中，建议你联系业务经理或拨打商家服务热线'
        }
    ]
    print(is_doudi(test_data)) # False
    print(is_doudi(test_data1)) # True
    print(is_doudi(test_data2))


    print('\n================ 测试is_clarify ==================')
    test_data = [
        {'role': 'assistant', 'tool_calls': [{'function': {'name': 'question_clarify', "arguments": "{}"}}]},
        {'role': 'user', 'content': '你好'}
    ]
    test_data1 = [
        {'role': 'assistant', 'tool_calls': [{'function': {'name': 'other_tool'}}]},
        {'role': 'user', 'content': '你好'}
    ]
    print(is_clarify(test_data))   # True
    print(is_clarify(test_data1))  # False


    print('\n================ 测试doudi_answer_reward ==================')
    memory_single = [{'role': 'assistant', 'content': '@业务经理 请查看'}]
    memory_single2 = [{'role': 'assistant', 'content': '好的'}]
    memory_group = [{'role': 'assistant', 'content': '@业务经理 请查看'}]
    memory_group2 = [{'role': 'assistant', 'content': '好的'}]
    print(doudi_answer_reward(memory_single, True, '', '', '单聊', 1))  # scene单聊，有@业务经理 -> 0
    print(doudi_answer_reward(memory_single2, True, '', '', '单聊', 1)) # scene单聊，无@业务经理 -> 1
    print(doudi_answer_reward(memory_group, True, '', '', '群聊', 1))   # 群聊，有@业务经理 -> 1
    print(doudi_answer_reward(memory_group2, True, '', '', '群聊', 1))  # 群聊，无@业务经理 -> 0


    print('\n================ 测试clarify_answer_reward ==================')
    memory_clarify = [
        {
        "role": "assistant",
        "tool_calls": [
          {
            "id": "call_eFXfnECqFslkPC1I5hN6RE5S",
            "type": "function",
            "function": {
              "arguments": "{}",
              "name": "question_clarify"
            }
          }
        ]
        },
        {
            'role': 'tool', 
            'content': '您是想办理入住，还是咨询退房？告诉我更多信息，这样我就可以更好的帮你了'
        },
        {'role': 'assistant', 'content': '您是想办理入住，还是咨询退房？'}
    ]
    memory_non_clarify = [
        {
        "role": "assistant",
        "tool_calls": [
          {
            "id": "call_eFXfnECqFslkPC1I5hN6RE5S",
            "type": "function",
            "function": {
              "arguments": "{}",
              "name": "question_clarify"
            }
          }
        ]
        },
        {
            'role': 'tool', 
            'content': '您是想办理入住，还是咨询退房？告诉我更多信息，这样我就可以更好的帮你了'
        },
        {'role': 'assistant', 'content': '您是想办理入住，还是咨询退房？告诉我更多信息，这样我就可以更好的帮你了'}
    ]
    memory_non_clarify1 = [
        {
        "role": "assistant",
        "tool_calls": [
          {
            "id": "call_eFXfnECqFslkPC1I5hN6RE5S",
            "type": "function",
            "function": {
              "arguments": "{}",
              "name": "question_clarify"
            }
          }
        ]
        },
        {
            'role': 'tool', 
            'content': '您是想办理入住，还是咨询退房？告诉我更多信息，这样我就可以更好的帮你了'
        },
        {'role': 'assistant', 'content': '这个问题需要你去找业务经理'}
    ]
    memory_non_clarify2 = [
        {
        "role": "assistant",
        "tool_calls": [
          {
            "id": "call_eFXfnECqFslkPC1I5hN6RE5S",
            "type": "function",
            "function": {
              "arguments": "{}",
              "name": "question_clarify"
            }
          }
        ]
        },
        {
            'role': 'tool', 
            'content': '请问您是想处理客人通过美团下单后进入飞猪系统的订单取消问题吗？如果是的话，可以让客人直接联系美团客服按他们的退改政策处理哦～'
        },
        {'role': 'assistant', 'content': '请问您是想处理客人通过美团下单后进入飞猪系统的订单取消问题吗？，可以让客人直接联系美团客服按他们的退改政策处理哦～'}
    ]
    memory_non_clarify3 = [
        {
        "role": "assistant",
        "tool_calls": [
          {
            "id": "call_eFXfnECqFslkPC1I5hN6RE5S",
            "type": "function",
            "function": {
              "arguments": "{}",
              "name": "question_clarify"
            }
          }
        ]
        },
        {
            'role': 'tool', 
            'content': '请问您是想处理客人通过美团下单后进入飞猪系统的订单取消问题吗？如果是的话，可以让客人直接联系美团客服按他们的退改政策处理哦～'
        },
        {'role': 'assistant', 'content': '请问您是想处理客人通过美团下单后进入飞猪系统的订单取消问题吗？'}
    ]
    print(clarify_answer_reward(memory_clarify, True, '', 1))        # 预期 1
    print(clarify_answer_reward(memory_non_clarify, True, '', 1))   # 预期 0
    print(clarify_answer_reward(memory_non_clarify1, True, '', 1))   # 预期 0
    print(clarify_answer_reward(memory_non_clarify2, True, '', 1))   # 预期 0
    print(clarify_answer_reward(memory_non_clarify3, True, '', 1))   # 预期 1


    print('\n================ 测试rule_judge_url ==================')
    memory_url = [
            {'role': 'user', 'content': '谢谢你'},
            {
                "role": "tool",
                "content": "#常用Q&A#\n1. 知识标题: 手机上传发票\n 知识目录: 伟大客观通用的知识库>>发票>>上传发票\n 类似问题：a. 手机可以上传发票吗\n 备选答案: a. [\"可以把发票发给飞小猪来协助上传。手机后台不支持上传发票，若需要自己上传的话请到电脑端商家后台，点左侧的财务管理-发票管理-底价发票-填写开票信息处上传，这是电脑商家的连接：\", \"https://hotel.fliggy.com/ebooking/login.htm#/\", \"https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1749635725089image.png\"]\n\n2. 知识标题: 不寄票\n 知识目录: 伟大客观通用的知识库>>发票>>发票问题\n 类似问题：a. 能不寄发票吗\n 备选答案: a. [\"纸质发票和手撕发票需要邮寄，如果您不想邮寄的话可以开电子发票，在左侧的财务管理-发票管理-底价发票-填写开票信息，选择电子发票开票即可\", \"https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1750045121093image.png\"]\n\n3. 知识标题: 批量上传发票\n 知识目录: 伟大客观通用的知识库>>发票>>上传发票\n 类似问题：a. 可以分多次把发票传上去么\n 备选答案: a. 可以批量上传，金额要和总金额对得上，对应账期的开票号需写在备注栏\n\n4. 知识标题: 开票金额问题\n 知识目录: 伟大客观通用的知识库>>发票>>开票信息\n 类似问题：a. 可以开总额的发票上传么\nb. 我有好几张发票，我在后台批量上传吗\n 备选答案: a. 可以开总金额发票，金额要和总金额一致，对应账期的开票号写在备注栏里就行\n\n5. 知识标题: 纸质发票邮寄\n 知识目录: 伟大客观通用的知识库>>发票>>开票信息\n 类似问题：a. 可以开纸质发票吗\nb. 纸质发票能到付么\nc. 纸质发票可以到付吗\n 备选答案: a. 纸质发票需要邮寄开票，邮寄地址如下收件人：阿里巴巴财务结算组联系电话：0571-26883163地址：西安市雁塔区天谷八路156号软件新城二期云汇谷下沉广场A8菜鸟驿站费用：仅支持寄付，不支持到付",
                "tool_call_id": "call_I2yiJZAhCQQcd9D3MFYrpbZM"
            },
            {'role': 'assistant', 'content': '纸质发票和手撕发票需要邮寄，参考https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1750045121093image.png'}
        ]
    memory_no_url = [
            {'role': 'user', 'content': '谢谢你'},
            {
                "role": "tool",
                "content": "#常用Q&A#\n1. 知识标题: 手机上传发票\n 知识目录: 伟大客观通用的知识库>>发票>>上传发票\n 类似问题：a. 手机可以上传发票吗\n 备选答案: a. [\"可以把发票发给飞小猪来协助上传。手机后台不支持上传发票，若需要自己上传的话请到电脑端商家后台，点左侧的财务管理-发票管理-底价发票-填写开票信息处上传，这是电脑商家的连接：\", \"https://hotel.fliggy.com/ebooking/login.htm#/\", \"https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1749635725089image.png\"]\n\n2. 知识标题: 不寄票\n 知识目录: 伟大客观通用的知识库>>发票>>发票问题\n 类似问题：a. 能不寄发票吗\n 备选答案: a. [\"纸质发票和手撕发票需要邮寄，如果您不想邮寄的话可以开电子发票，在左侧的财务管理-发票管理-底价发票-填写开票信息，选择电子发票开票即可\", \"https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1750045121093image.png\"]\n\n3. 知识标题: 批量上传发票\n 知识目录: 伟大客观通用的知识库>>发票>>上传发票\n 类似问题：a. 可以分多次把发票传上去么\n 备选答案: a. 可以批量上传，金额要和总金额对得上，对应账期的开票号需写在备注栏\n\n4. 知识标题: 开票金额问题\n 知识目录: 伟大客观通用的知识库>>发票>>开票信息\n 类似问题：a. 可以开总额的发票上传么\nb. 我有好几张发票，我在后台批量上传吗\n 备选答案: a. 可以开总金额发票，金额要和总金额一致，对应账期的开票号写在备注栏里就行\n\n5. 知识标题: 纸质发票邮寄\n 知识目录: 伟大客观通用的知识库>>发票>>开票信息\n 类似问题：a. 可以开纸质发票吗\nb. 纸质发票能到付么\nc. 纸质发票可以到付吗\n 备选答案: a. 纸质发票需要邮寄开票，邮寄地址如下收件人：阿里巴巴财务结算组联系电话：0571-26883163地址：西安市雁塔区天谷八路156号软件新城二期云汇谷下沉广场A8菜鸟驿站费用：仅支持寄付，不支持到付",
                "tool_call_id": "call_I2yiJZAhCQQcd9D3MFYrpbZM"
            },
            {'role': 'assistant', 'content': '纸质发票和手撕发票需要邮寄'}
        ]
    print(rule_judge_url(memory_url))     # 返回1
    print(rule_judge_url(memory_no_url))  # 返回0


    print('\n================ 测试rule_judge_forbidden ==================')
    memory_forbidden = [{'role': 'assistant', 'content': '请联系业务经理获取更多信息'}]
    memory_not_forbidden = [{'role': 'assistant', 'content': '您好！这里是正常回复'}]
    print(rule_judge_forbidden(memory_forbidden))      # 0 禁止
    print(rule_judge_forbidden(memory_not_forbidden))  # 1 允许

