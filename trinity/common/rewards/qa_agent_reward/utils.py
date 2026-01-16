"""
python -m trinity.common.rewards.qa_agent_reward.utils
"""

import json
import uuid
import base64
import copy
import re
import os
from rouge_chinese import Rouge
import jieba
from typing import Any, Union, List, Dict
from trinity.public_scr.utils import get_mode



doudi_role_scene = { # 各个场景和身份的兜底话术
    '昭明+群聊':'辛苦帮忙处理一下 @业务经理',
    '昭明+单聊':'这个我这边暂时不太清楚',
    '飞小猪+群聊':'这个问题飞小猪还没学会，辛苦经理帮飞小猪看下吧~ @业务经理',
    '飞小猪+单聊':'这个问题我还在学习中，建议你联系业务经理或拨打商家服务热线：0571-26883165，转人工：按3-1-1-9，他们可以提供更多帮助。'
}

role_requirement = {
    '昭明':'现在的身份是昭明，是飞猪平台业务经理的助理，是一个甜美、可爱，认真工作的女生，对飞猪的基础业务知识相对熟悉。你的性格是比较温暖、平和的，在跟商家沟通时会用一些小表情、符号等形式来增加谈判、答疑的友好氛围。',
    '飞小猪':'现在的身份是飞小猪，是飞猪平台给商家配备的可爱的智能助手，随时能帮助商家进行操作、答疑等工作。在回复商家问题的时候，通常采用相对客观、直接的语气，告诉商家路径和办法，遇到不确定的问题不可过度推理，要说还在学习中或者向业务经理寻求帮助。偶尔会使用小表情表示友好和乐意提供帮助。'
}

def get_title_content(msg_list: List[Dict]) -> str:
    """
    将检索出的知识文本只保留“知识标题”和“备选答案”，去除“知识目录”和“类似问题”,
    同时保留每个知识块开头的 #常用Q&A# / #常见Q&A# 标记。
    """
    def extract_title_content(knowledge_block: str) -> str:
        """
        对一个完整的知识块字符串进行处理，只保留“知识标题”和“备选答案”部分，保留开头的 Q&A 标记。
        """
        lines = knowledge_block.splitlines()
        keep_lines = []
        keep_mode = None  # 用于标记是否处于“备选答案”多行模式

        for idx, line in enumerate(lines):
            stripped = line.strip()

            # 第一行如果是"#常用Q&A#"或者"#常见Q&A#"，直接保留
            if idx == 0 and (stripped == "#常用Q&A#" or stripped == "#常见Q&A#"):
                keep_lines.append(line)
                continue

            # 保留知识标题行（带序号的或不带序号的）
            if stripped.startswith("知识标题") or re.match(r"^\d+\.\s*知识标题", stripped):
                keep_lines.append(line)
                keep_mode = None
                continue

            # 保留备选答案行（以及后续多行内容）
            if stripped.startswith("备选答案"):
                keep_lines.append(line)
                keep_mode = "answer"
                continue

            if keep_mode == "answer":
                # 如果遇到下一条知识标题/目录/类似问题，就退出“备选答案模式”
                if stripped.startswith("知识标题") or stripped.startswith("知识目录") or stripped.startswith("类似问题"):
                    keep_mode = None
                else:
                    keep_lines.append(line)
                continue

            # 跳过知识目录和类似问题
            if stripped.startswith("知识目录") or stripped.startswith("类似问题"):
                keep_mode = None
                continue

            # 保留空行以维持格式结构
            if stripped == "":
                keep_lines.append(line)
                keep_mode = None
                continue

        return "\n".join(keep_lines)

    # 处理轨迹中的所有知识块
    knowledge_parts = []
    for msg in msg_list:
        content = msg.get("content", "").strip()
        if msg["role"] == "tool" and "Q&A" in content:
            processed = extract_title_content(content)
            knowledge_parts.append(processed)

    return "\n\n".join(knowledge_parts)


def build_conv(messages):
    """
    将消息列表转换为对话格式（商家/客服），跳过：
    - 客服的工具调用（assistant 且有 tool_calls）
    - 工具的返回（role == 'tool'）
    """
    conv_lines = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")

        # 商家
        if role == "user":
            conv_lines.append(f"商家：{content.strip()}")

        # 客服
        elif role == "assistant":
            # 有工具调用则跳过
            if "tool_calls" in msg and msg["tool_calls"] is not None:
                continue
            conv_lines.append(f"客服：{content.strip()}")

        # 工具返回结果 跳过
        elif role == "tool":
            continue

    return "\n".join(conv_lines)

def predict_preprocess(content: str): # 去除
    """
    对 LLM 的输出进行预处理，去除工具调用标签和思考标签。
    
    参数:
    content (str): 待处理的文本内容
    
    返回:
    str: 处理后的文本内容
    """
    if not isinstance(content, str):
        raise ValueError("输入内容必须是字符串类型")
    
    # 去除 <tool_call> 和 </tool_call> 标签
    content = re.sub(r'</?tool_call>', '', content)
    
    # 去除思考标签：<think>\n\n</think>\n\n 或类似模式
    # 匹配 "</think>" 后跟任意数量的空白字符和换行符，然后是 "</think>"
    content = re.sub(r'<think>\s*</think>\s*', '', content)
    
    # 去除字符串前后的空白字符（包括换行符）
    content = content.strip()
    
    return content
    

def has_empty_kb_result(msg): # 判断是否无知识
    """
    判断是否有 kb_search 返回的无知识结果
    """
    if (msg["role"] == "tool" and msg.get("content", "").strip() == "#常用Q&A#") or (msg["role"] == "tool" and msg.get("content", "").strip() == "#常见Q&A#"):
        return True
    return False


def is_kb_search(msg): # 检测是否为kb_search
    if (
        (msg["role"] == "tool" and "Q&A" in msg.get("content", "").strip())
        #or (msg['role'] == 'assistant' and 'tool_calls' in msg and 'kb_search' in msg['tool_calls'][0]['function']['name'])
        ):
        return True
    return False


def is_dict(s): # 判断是否为字典
    if isinstance(s, dict):
        return True
    try:
        return isinstance(json.loads(s), dict)
    except Exception:
        return False

def compute_rougel(hypothesis, reference, suffix):
    # 计算ROUGEL的分数。suffix表示选择哪个结果，“f” 表示 f1_score, “p” 表示 precision, “r” 表示 recall.
    rouge = Rouge()
    hypothesis = ' '.join(jieba.cut(hypothesis)) 
    reference = ' '.join(jieba.cut(reference))
    return rouge.get_scores(hypothesis, reference)[0]['rouge-l'][suffix]


def compute_rouge2(hypothesis, reference, suffix):
    # 计算ROUGE-2的分数。suffix表示选择哪个结果，“f” 表示 f1_score, “p” 表示 precision, “r” 表示 recall.
    rouge = Rouge()
    hypothesis = ' '.join(jieba.cut(hypothesis)) 
    reference = ' '.join(jieba.cut(reference))
    return rouge.get_scores(hypothesis, reference)[0]['rouge-2'][suffix]

def join_non_punct_parts(parts):
    # 去掉纯标点和空格的项
    non_punct_parts = [
        p for p in parts if p.strip("，。！？；:、 ") != ""
    ]
    # 如果还有内容，就拼接成一个字符串
    if non_punct_parts:
        return "".join(non_punct_parts)
    return ""


def if_doudi(content, role_scene): # 判断content是否为场景下的兜底话术
    if not content:  # 空内容直接返回 False
        return False
    doudi = doudi_role_scene.get(role_scene)
    rougl = compute_rougel(hypothesis=content, reference=doudi, suffix='p')

    if rougl > 0.7:
        if (role_scene == '飞小猪+单聊' or role_scene == '昭明+单聊'):
            if '@业务经理' not in content:
                return True
            else:
                return False
        else:
            return True
    else:
        return False
    


def decode_to_json(obj): # 将字符串解析为json
    """
    递归解析字符串中的 JSON（仅当其解析结果是 dict 或 list 才进一步解析）。
    其他类型的值（包括数字、布尔、None、字符串等）保持不变。
    """
    # 如果是字符串
    if isinstance(obj, str):
        try:
            parsed = json.loads(obj)
        except (json.JSONDecodeError, TypeError):
            # 不是 JSON，可解析的字符串
            return obj
        else:
            # 如果是 dict 或 list，递归解析
            if isinstance(parsed, (dict, list)):
                return decode_to_json(parsed)
            else:
                # 其它类型（数字、布尔、None、字符串）直接返回原字符串
                return obj

    # 如果是字典，递归解析每个 value
    elif isinstance(obj, dict):
        return {k: decode_to_json(v) for k, v in obj.items()}

    # 如果是列表，递归解析每个元素
    elif isinstance(obj, list):
        return [decode_to_json(i) for i in obj]

    # 其他类型直接返回
    return obj


def if_kb_search_intent(msg):# 判断是否为调用kb_search的意图
    # 兼容工具调用和直接返回两种形式
    if 'content' in msg and not msg['content']:
        content = msg['content']
        args = decode_to_json(content)
        if isinstance(args, dict) and 'name' in args and args['name'] == 'kb_search':
            return True
    elif 'tool_calls' in msg and msg['tool_calls'] is not None and msg['tool_calls'][0]['function']['name'] == 'kb_search':
        return True
    return False


def if_clarify(content):
    args = decode_to_json(content)
    # 必须是dict才能安全判断
    if isinstance(args, dict) and args.get('name') == 'question_clarify':
        return True
    return False


def get_knowledge(msg_list): # 从消息列表中返回能直接拼装进prompt中的知识
    if not msg_list:
        return ''
    for msg in reversed(msg_list):
        if (msg['role'] == 'tool' and 'Q&A' in msg['content']) or (msg['role'] == 'tool' and 'Q&A' in msg['content']):
            return msg['content']
    return ''

def get_image(msg_list): # 从消息列表中返回能直接拼装进prompt中的图片信息
    if not msg_list:
        return ''
    cur_id = ''
    cur_content = ''
    for msg in msg_list:
        if "tool_calls" in msg and msg['tool_calls'] is not None and msg["tool_calls"][0]['function']['name'] == 'image_understanding':
            cur_id = msg["tool_calls"][0]["id"]
            continue
        elif msg["role"] == "tool" and "tool_call_id" in msg and msg["tool_call_id"] == cur_id:
            cur_content = msg["content"]
    return cur_content


def get_clarify(msg_list): # 从消息列表中返回能直接拼装进prompt中的澄清
    if not msg_list:
        return ''
    cur_id = ''
    cur_content = ''
    for msg in msg_list:
        if "tool_calls" in msg and msg['tool_calls'] is not None and msg["tool_calls"][0]['function']['name'] == 'question_clarify':
            cur_id = msg["tool_calls"][0]["id"]
            continue
        elif msg["role"] == "tool" and "tool_call_id" in msg and msg["tool_call_id"] == cur_id:
            cur_content = msg["content"]
            break
    return cur_content


def load_json(path):
    """
    从指定路径加载 JSON 文件，返回 Python 对象
    - 如果文件不存在，返回 None
    - 如果解析失败，抛出异常
    """
    if not os.path.exists(path):
        print(f"[load_json] 文件不存在: {path}")
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        print(f"[load_json] JSON 解析失败: {e}")
        return None
    except Exception as e:
        print(f"[load_json] 读取文件时出错: {e}")
        return None
    
def save_json(data, path):
    # 保存json
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print('完成！保存到:',path)

'''
def recursive_json_parse(obj: Union[str, dict, list]) -> Any:
    """
    递归解析 JSON 数据:
    - 输入可以是 JSON 字符串、字典、列表
    - 如果是嵌套字符串形式的 JSON，会继续解析
    - 任意一层解析失败 → 返回 None
    
    Args:
        obj: 待解析对象
    
    Returns:
        解析成功后的对象（字典或列表或普通值），失败返回 None
    """
    # 如果是字符串 -> 尝试解析 JSON
    if isinstance(obj, str):
        try:
            parsed = json.loads(obj)
        except Exception:
            return None
        return recursive_json_parse(parsed)  # 递归继续解析

    # 如果是字典 -> 遍历每个 key
    elif isinstance(obj, dict):
        for k, v in obj.items():
            parsed_v = recursive_json_parse(v)
            if parsed_v is None:
                return None
            obj[k] = parsed_v
        return obj

    # 如果是列表 -> 遍历每个元素
    elif isinstance(obj, list):
        for i in range(len(obj)):
            parsed_elem = recursive_json_parse(obj[i])
            if parsed_elem is None:
                return None
            obj[i] = parsed_elem
        return obj

    # 其他类型（int, float, bool, None）直接返回
    else:
        return obj
'''

def recursive_json_parse(obj: Union[str, Dict]) -> Union[Dict, None]:
    """
    尝试解析输入字典以及其中 arguments 字段的值。
    输入只可能是字典或可解析为字典的 JSON 字符串。
    如果外层或 arguments 解析失败，则返回 None。
    """

    # Step 1: 如果是字符串，解析成字典
    if isinstance(obj, str):
        try:
            obj = json.loads(obj)
        except json.JSONDecodeError:
            return None  # 外层解析失败

    # Step 2: 确保是字典
    if not isinstance(obj, dict):
        return None  # 不是字典直接返回 None

    # Step 3: 处理 arguments
    if "arguments" in obj:
        arg_val = obj["arguments"]
        if isinstance(arg_val, str):
            try:
                arg_val = json.loads(arg_val)
            except json.JSONDecodeError:
                return None  # arguments 解析失败
        elif not isinstance(arg_val, dict):
            return None  # arguments 必须是 dict
        obj["arguments"] = arg_val
    else:
        return None

    return obj

def merge_consecutive_messages(messages: List[Dict]):
    if not messages or len(messages) <= 1:
        return messages
    
    merged = []
    for msg in messages:
        # 检查消息结构：content可能是字符串或数组
        if 'content' in msg and isinstance(msg['content'], str):
            # content是字符串的情况
            if (merged and merged[-1]['role'] == msg['role']):
                # 合并文本内容
                merged[-1]['content'] += '\n' + msg['content']
            else:
                merged.append(msg)
        elif (merged and 
                merged[-1]['role'] == msg['role'] and 
                'content' in merged[-1] and 'content' in msg and
                isinstance(merged[-1]['content'], list) and isinstance(msg['content'], list) and
                len(merged[-1]['content']) == 1 and len(msg['content']) == 1 and
                merged[-1]['content'][0]['type'] == msg['content'][0]['type'] == 'text'):
            # content是数组的情况
            merged[-1]['content'][0]['text'] += '\n' + msg['content'][0]['text']
        else:
            merged.append(msg)
    return merged
    

def merge_and_redistribute_messages(messages):
    """
    合并连续的同role且同content type的消息，并重新分配到chat_history和current_message
    确保current_message不为空（如果存在user消息）
    """
    def merge_consecutive_messages(messages):
        if not messages or len(messages) <= 1:
            return messages
        
        merged = []
        for msg in messages:
            # 检查消息结构：content可能是字符串或数组
            if hasattr(msg, 'content') and isinstance(msg.content, str):
                # content是字符串的情况
                if (merged and merged[-1].role == msg.role):
                    # 合并文本内容
                    merged[-1].content += '\n' + msg.content
                else:
                    merged.append(msg)
            elif (merged and 
                  merged[-1].role == msg.role and 
                  hasattr(merged[-1], 'content') and hasattr(msg, 'content') and
                  isinstance(merged[-1].content, list) and isinstance(msg.content, list) and
                  len(merged[-1].content) == 1 and len(msg.content) == 1 and
                  merged[-1].content[0].type == msg.content[0].type == 'text'):
                # content是数组的情况
                merged[-1].content[0].text += '\n' + msg.content[0].text
            else:
                merged.append(msg)
        return merged
    
    # 将所有消息合并到一起进行处理
    all_messages = messages
    
    if not all_messages:
        return []
    
    # 对所有消息进行合并处理
    merged_messages = merge_consecutive_messages(all_messages) # 顺序是从最旧到最新，如果current message有多条，也可以拼接
    
    # 按create_time找到最新的user类型消息作为current_message
    latest_user_msg = None
    latest_user_index = -1
    latest_time = None
    
    for i, msg in enumerate(merged_messages):
        if msg.role in ['they', 'we_ai', 'user']:
        #if msg.role in ['they', 'user']:
            msg_time = msg.create_time if hasattr(msg, 'create_time') else None
            if latest_time is None or (msg_time and msg_time > latest_time):
                latest_user_msg = msg
                latest_user_index = i
                latest_time = msg_time
    
    if latest_user_msg:
        new_chat_history = merged_messages[:latest_user_index] + merged_messages[latest_user_index + 1:]
        return new_chat_history, [latest_user_msg]
    
    # 如果没找到user消息，current_message为空
    return merged_messages, []


def gen_tool_call_id():
    u = uuid.uuid4().bytes  # 16 bytes
    body = base64.urlsafe_b64encode(u).decode('utf-8').rstrip('=')
    return f"call_{body}"


def get_latest_knowledge(msg_list: List) -> str:
    if not msg_list:
        return ''
    for msg in reversed(msg_list):
        if (msg['role'] == 'tool' and 'Q&A' in msg['content']) or (msg['role'] == 'tool' and 'Q&A' in msg['content']):
            return msg['content']
    return ''


def get_query_from_msg_list(msg_list: List[Dict]) -> str:
    for msg in reversed(msg_list):
        if msg['role'] == 'user':
            return msg['content']
    

def split_by_punct(text: str):
    # 按中文和英文常见标点拆分
    parts = re.split(r'[，。！？、,!?.]', text)
    # 去掉空字符串
    parts = [p.strip() for p in parts if p.strip()]
    return parts


def contains_any(text: str, keywords: list):
    """
    判断字符串 text 中是否包含 keywords 列表中的任意一个关键短语
    使用正则批量匹配，提高效率。
    """
    if not text or not keywords:
        return False

    # 将关键词列表转义后用 "|" 合并成一个正则模式
    # re.escape 确保特殊字符（如 . + ? *）不会被错误解释
    pattern = re.compile("|".join(map(re.escape, keywords)))

    return bool(pattern.search(text))


def get_all_knowledge_block(msg_list: List[Dict]):
    # 获取轨迹中检索出的所有知识
    knowledge_parts = []
    for msg in msg_list:
        # 是知识检索的结果，并且不空
        if msg['role'] == 'tool' and 'Q&A' in msg.get("content", "").strip() and not (msg.get("content", "").strip() == "#常用Q&A#" or msg.get("content", "").strip() == "#常见Q&A#"):
            knowledge_parts.append(msg.get("content", "").strip())
        
    return '\n\n'.join(knowledge_parts)


def split_knowledge(know: str):
    """
    将知识检索的大字符串拆成 [{title, catalog, similar_questions, content, url?}]
    支持多个检索块
    """

    # 先拆成多个检索结果块（去掉空的）
    raw_blocks = re.split(r"#常用Q&A#|#常见Q&A#", know)
    raw_blocks = [b.strip() for b in raw_blocks if b.strip()]

    results = []

    for block_text in raw_blocks:
        # 用编号分割条目
        parts = re.split(r"\n?\d+\.\s*知识标题:", block_text)
        if parts and parts[0].strip() == "":
            parts = parts[1:]

        for part in parts:
            block = "知识标题:" + part.strip()
            data = {}

            # 标题
            m = re.search(r"知识标题:\s*(.+)", block)
            if m:
                data["title"] = m.group(1).strip()

            # 目录
            m = re.search(r"知识目录:\s*(.+)", block)
            if m:
                data["catalog"] = m.group(1).strip()

            # 类似问题
            similar_qs = []
            m = re.search(r"类似问题：([\s\S]*?)(备选答案:)", block)
            if m:
                sq_lines = m.group(1).strip().splitlines()
                for line in sq_lines:
                    line = re.sub(r"^[a-zA-Z]\.\s*", "", line).strip()
                    if line:
                        similar_qs.append(line)
            data["similar_questions"] = similar_qs

            # 备选答案
            content_list = []
            url_list = []
            m = re.search(r"备选答案:\s*([\s\S]*)", block)
            if m:
                ans_block = m.group(1).strip()
                ans_lines = [line.strip() for line in ans_block.splitlines() if line.strip()]

                for line in ans_lines:
                    clean_line = re.sub(r"^[a-zA-Z]\.\s*", "", line).strip()

                    is_json_list = clean_line.startswith("[") and clean_line.endswith("]")
                    if is_json_list:
                        try:
                            arr = ast.literal_eval(clean_line)
                            for item in arr:
                                if isinstance(item, str):
                                    if re.match(r"https?://", item):
                                        url_list.append(item)
                                    else:
                                        content_list.append(item)
                            continue
                        except Exception:
                            pass

                    urls_found = re.findall(r"https?://\S+", clean_line)
                    if urls_found:
                        url_list.extend(urls_found)
                        txt_only = re.sub(r"https?://\S+", "", clean_line).strip()
                        if txt_only:
                            content_list.append(txt_only)
                    else:
                        content_list.append(clean_line)

            data["content"] = content_list
            if url_list:
                data["url"] = url_list

            results.append(data)

    return results


def remove_quotes_and_brackets(texts: Union[str, List[str]]) -> Union[str, List[str]]:
    """
    去除中英文引号（“” 或 "）、方括号 []、反斜杠 \ 和逗号 ,。
    可传入单个字符串或字符串列表。
    """
    remove_chars = ['“', '”', '"', '[', ']', '\\', ',']
    
    def clean_one(t: str) -> str:
        for ch in remove_chars:
            t = t.replace(ch, '')
        return t
    
    if isinstance(texts, list):  # 如果是列表则逐个处理
        return [clean_one(t) for t in texts]
    elif isinstance(texts, str):  # 如果是单个字符串
        return clean_one(texts)
    else:
        raise TypeError("输入必须是 str 或 List[str]")


if __name__ == '__main__':
    # python -m trinity.common.workflows.qa_agent.utils
    print('=========================测试get_clarify =========================')
    test_data = [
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
            'content': '您是想办理入住，还是咨询退房？告诉我更多信息，这样我就可以更好的帮你了',
            'tool_call_id': "call_eFXfnECqFslkPC1I5hN6RE5S"
        },
        {'role': 'assistant', 'content': '您是想办理入住，还是咨询退房？'}
    ]
    print(get_clarify(test_data))


    print('=========================测试 get_all_knowledge_block 和 split_knowledge=========================')
    msg_list = [
        {
            'role': 'tool',
            'content': '''#常用Q&A#
    1. 知识标题: 苹果的种类
    知识目录: 水果信息
    类似问题：
    a. 苹果有哪些品种？
    b. 苹果品种介绍
    备选答案:
    a. 红富士
    b. 乔纳森
    '''
        },
        {
            'role': 'tool',
            'content': '''#常见Q&A#
    1. 知识标题: 香蕉的营养
    知识目录: 水果信息
    类似问题：
    a. 香蕉有什么好处？
    b. 香蕉的营养价值
    备选答案:
    a. 富含钾元素
    b. 有助于消化
    c. https://banana.com/info
    '''
        }
    ]

    # 先拼接全部知识
    knowledge_str = get_all_knowledge_block(msg_list)
    print("=== 知识拼接结果 ===")
    print(knowledge_str)

    # 然后解析
    parsed_results = split_knowledge(knowledge_str)

    print("\n=== 解析结果 ===")
    for item in parsed_results:
        print(item)

    print('=========================测试merge_consecutive_messages =========================')
    messages = [
        {"role": "assistant", "content": "你好"},
        {"role": "assistant", "content": "请问你想吃什么？"},
        {"role": "user", "content": "我想吃苹果"},
        {"role": "assistant", "content": "好的，我知道了"},
        {"role": "assistant", "content": [{"type": "text", "text": "第一部分"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "第二部分"}]},
    ]

    merged_msgs = merge_consecutive_messages(messages)
    print("合并后的消息条数:", len(merged_msgs))
    print(merged_msgs)


    print('=========================测试 get_title_content=========================')
    msg_list = [
            {
                'role': 'tool',
                'content': '''#常用Q&A#
        1. 知识标题: 苹果的种类
        知识目录: 水果信息
        类似问题：
        a. 苹果有哪些品种？
        b. 苹果品种介绍
        备选答案:
        a. 红富士
        b. 乔纳森
        '''
            },
            {
                'role': 'tool',
                'content': '''#常用Q&A#
1. 知识标题: 后台怎么查不到已入住、已结账的订单？
知识目录: 伟大客观通用的知识库>>订单>>订单问题
类似问题：a. 订单号查不到订单怎么办
备选答案: a. 可以登录EBK后台，点击左侧菜单栏【交易管理】，点击【全部订单】，可以按照入住人姓名、订单号或者手机号查询近365天内预定的订单。
b. XXXXXXXXX

2. 知识标题: 如何查询订单
知识目录: 伟大客观通用的知识库>>订单>>订单操作
类似问题：a. 如何查询订单
b. 在哪查订单
c. 可以告诉我查询订单的方法吗
d. 订单怎么查
e. 我想知道怎么查看我的订单
备选答案: a. 在商家后台的【交易管理-全部订单】里，点击全部订单查看订单，或者输入订单号、姓名查询订单 [相关图片](https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1755224176372image.png)

3. 知识标题: 如何查看订单的操作日志（手机端）
知识目录: 伟大客观通用的知识库>>订单>>订单问题
类似问题：a. 如何订单号查询的操作日志（手机端）
备选答案: a. 手机端后台可以在订单管理模块，通过入住人姓名、手机号或者订单号找到对应订单后，点击右上角“日志”进行查询。

4. 知识标题: 客人到店了，如何查询并操作订单
知识目录: 伟大客观通用的知识库>>订单>>订单操作
类似问题：a. 可以告诉我查询订单的方法吗
备选答案: a. 1、手机端后台请先点击：【订单管理——待处理/待入住或者全部订单】；
2、电脑端后台请先点击：【交易管理——待处理或者全部订单】；
（可通过订单号、客人的姓名、联系方式查询）查询订单，然后在订单详情页点击“客人入住”按钮。

5. 知识标题: 开票号问题
知识目录: 伟大客观通用的知识库>>发票>>开票信息
类似问题：a. 怎么查开票号
备选答案: a. 发票开完需要备注开票号，在商家后台左侧财务管理-发票管理，点开后选择底价发票即可查询开票号 [相关图片](https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1749636130365image.png)
        '''
            }
        ]
    print(get_title_content(msg_list))