# -*- coding: utf-8 -*-
"""
@Time ： 2025/3/17 20:46
@Auth ： guangling
@File ：helpers.py
@IDE ：PyCharm
"""
from datetime import datetime
from typing import List
import json
# from langchain_core.messages import ToolMessage, HumanMessage, AIMessage
# from config.states import AgentMessagesState
import logging
from pyosr.sdk import hsf_generic_service

# from utils.schema import ChatMessage

import re
from typing import List, Dict
from pdf2image import convert_from_bytes
from io import BytesIO
import emoji
import time 
import requests
import oss2



def convert_new_to_old(msg_list: List):
    """
    将消息 list 按 create_time 从最新到最旧排序
    （假设 create_time 格式为 'YYYY-mm-dd HH:MM:SS'）

    :param msg_list: 消息对象列表（对象需有 create_time 属性）
    :return: 排序后的新列表（最新 → 最旧）
    """

    def parse_time_safe(t):
        """安全解析 create_time，解析失败的放到最旧"""
        try:
            return datetime.strptime(t, "%Y-%m-%d %H:%M:%S")
        except Exception:
            return datetime.min  # 无法解析的时间排最后

    return sorted(
        msg_list,
        key=lambda msg: parse_time_safe(getattr(msg, 'create_time', '')),
        reverse=True  # 最新在前
    )




def merge_and_redistribute_messages(chat_history, current_message):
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
    all_messages = []
    if chat_history:
        all_messages.extend(chat_history)
    if current_message:
        all_messages.extend(current_message)
    
    if not all_messages:
        return [], []
    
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


def has_pdf(messages):
    for msg in messages:
        orig_type = getattr(msg, 'content_type', None) or getattr(msg, 'message_type', None)
        if orig_type == 'IMAGE' and msg.content.endswith('.pdf'):
            return True
    return False


# 转换pdf为图片
def pdf_to_image(url):
    response = requests.get(url)
    pdf_bytes = response.content
    images = convert_from_bytes(pdf_bytes)
    img = images[0]

    # 创建一个BytesIO对象
    img_bytes = BytesIO()

    # 把图片保存到内存字节流中，指定你想要的格式（如'PNG', 'JPEG', 'BMP'等）
    img.save(img_bytes, format='PNG')

    # 如果后面要读这个字节流内容，记得把流指针回到头部
    img_bytes.seek(0)
    image_name = "luoxia/qa_image_data/qa_image_" + str(int(round(time.time() * 1000))) + ".png"
    bucket.put_object(image_name, img_bytes)

    # object_name = 'luoxia/qa_image_data/qa_image_202303171924.png'
    url = bucket.sign_url('GET', image_name, 6000, slash_safe=True)
    return url


def convert_pdf_to_image(messages, field_name):
    for idx, msg in enumerate(messages):
        orig_type = getattr(msg, 'content_type', None) or getattr(msg, 'message_type', None)
        if orig_type == 'IMAGE' and msg.content.endswith('.pdf'):
            print(f"[pdf->image][Before][{field_name}][{idx}] {msg}")
            msg.content = pdf_to_image(msg.content)
            print(f"[pdf->image][After][{field_name}][{idx}] {msg}")
    return messages

def remove_emoji_v1(text):
    """
    使用emoji库去除字符串中的emoji
    """
    # 方法1：使用emoji.demojize然后用正则替换
    # return re.sub(r':[^:]+:', '', emoji.demojize(text))
    
    # 方法2：直接替换emoji为空字符串
    return emoji.replace_emoji(text, replace='')

def unescape_unicode_if_needed(text: str) -> str:
    """
    仅在检测到文本中包含 \\uXXXX 形式的 Unicode 转义序列时才进行解码；
    否则原样返回。
    """
    # 简单判断：只要出现 \\u 后跟 4 位十六进制字符就视为需要解码
    if re.search(r'\\u[0-9a-fA-F]{4}', text):
        return text.encode('utf-8').decode('unicode_escape')
    return text

def strip_think(text: str) -> str:
    """
    去掉 <think>...</think> 标签及其包裹的内容。
    如果标签跨多行也能处理。
    """
    # (?s) 让 . 可以匹配换行符
    pattern = r'(?s)<think>.*?</think>'
    return re.sub(pattern, '', text).strip()

'''
def create_tool_call_message(tool_calls: List[Dict]):
        """
        创建包含工具调用的AIMessage
        
        Args:
            tool_calls: 工具调用列表
            
        Returns:
            包含工具调用的AIMessage
        """
        if not tool_calls:
            return None
        
        # 构造additional_kwargs格式
        additional_kwargs = {
            'tool_calls': []
        }
        
        for i, tool_call in enumerate(tool_calls):
            function_call = {
                'index': i,
                'id': tool_call['id'],
                'function': {
                    'arguments': json.dumps(tool_call['args']),
                    'name': tool_call['name']
                },
                'type': 'function',
            }
            additional_kwargs['tool_calls'].append(function_call)
        
        # 创建AIMessage
        message = AIMessage(
            content='',  # 工具调用时内容为空
            additional_kwargs=additional_kwargs,
            tool_calls=tool_calls
        )
        
        return message
'''

'''
def is_kb_search_called(state):
    for message in state.get('messages'):
        if isinstance(message, ToolMessage) and message.name == 'kb_search':
            return True
    return False

def is_question_clarify_called(state: AgentMessagesState):
    for message in state.get('messages'):
        if isinstance(message, ToolMessage) and message.name == 'question_clarify':
            return True
    return False
'''
def extract_content_and_images(text):
    """
    从文本中提取图片链接和纯文本内容
    
    Args:
        text (str): 输入的文本内容
        
    Returns:
        tuple: (纯文本内容, 图片链接列表)
    """
    # 初始化结果
    image_links = []
    content = text
    
    # 匹配 Markdown 格式的图片链接 ![任意文本](链接)
    markdown_pattern = r'!\[.*?\]\((https?://[^\s\)]+)\)'
    markdown_matches = re.finditer(markdown_pattern, text)
    
    # 提取 Markdown 格式的图片链接
    for match in markdown_matches:
        image_links.append(match.group(1))
        # 从内容中删除整个 Markdown 图片标记
        content = content.replace(match.group(0), '')
    
    # 匹配直接的 URL 链接（图片格式）
    url_pattern = r'https?://[^\s]+\.(?:jpg|jpeg|png|gif|bmp|webp)'
    url_matches = re.finditer(url_pattern, content)
    
    # 收集所有直接的图片 URL
    url_links = []
    for match in url_matches:
        url = match.group(0)
        if url not in image_links:  # 避免重复
            url_links.append(url)
            
    # 将直接的图片 URL 从内容中删除
    for url in url_links:
        content = content.replace(url, '')
    
    # 合并所有图片链接
    image_links.extend(url_links)
    
    # 清理其他 Markdown 语法
    # 清理链接格式 [文本](链接)
    content = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', content)
    # 清理粗体
    content = re.sub(r'\*\*(.*?)\*\*', r'\1', content)
    # 清理斜体
    content = re.sub(r'\*(.*?)\*', r'\1', content)
    # 清理代码块
    content = re.sub(r'```.*?```', '', content, flags=re.DOTALL)
    # 清理行内代码
    content = re.sub(r'`(.*?)`', r'\1', content)
    
    # 清理多余的空白字符
    content = ' '.join(content.split())
    
    return content.strip(), image_links

def parse_markdown_to_plain_text(text):
    """
    解析markdown格式，将其转换为纯文本
    主要处理：
    1. 链接格式 [text](url) -> url
    2. 加粗格式 **text** -> text
    3. 斜体格式 *text* -> text
    4. 代码格式 `text` -> text
    """
    if not text:
        return text
    
    # 处理链接格式 [text](url) -> url
    text = re.sub(r'\[([^\]]*)\]\(([^)]+)\)', r'\2', text)
    
    # 处理加粗格式 **text** -> text
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
    
    # 处理斜体格式 *text* -> text (但不影响已处理的**)
    text = re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)', r'\1', text)
    
    # 处理行内代码格式 `text` -> text
    text = re.sub(r'`([^`]+)`', r'\1', text)
    
    # 处理代码块格式 ```text``` -> text
    text = re.sub(r'```[^`]*```', lambda m: m.group(0).replace('```', ''), text, flags=re.DOTALL)
    
    return text
def extract_http_image_links(text: str) -> List[str]:
    """
    从字符串中提取所有 http/https 图片链接，返回列表（已去重，保持原顺序）。
    """
    if not text:
        return []

    # 1. 先提取所有 http/https URL
    url_re = re.compile(
        r'https?://[^\s\'"<>]+',
        re.IGNORECASE
    )
    urls = url_re.findall(text)

    # 2. 再过滤出图片后缀
    img_ext = re.compile(
        r'\.(?:jpe?g|png|gif|bmp|webp|svg)\b',
        re.IGNORECASE
    )
    seen = set()
    imgs = []
    for u in urls:
        if img_ext.search(u) and u not in seen:
            seen.add(u)
            imgs.append(u)
    return imgs

def multi_round_query_text(current_message, chat_history):
    """
    拼接current_message和chat_history中所有商家（role为they/商家/用户等）发言，返回拼接后的query字符串
    current_message: list of dict, e.g. [{...}]
    chat_history: list of dict, e.g. [{...}]
    """
    query_parts = []
    if current_message and isinstance(current_message, list):
        for msg in current_message:
            content = msg.get('content', '')
            if content:
                query_parts.append(content)
    if chat_history and isinstance(chat_history, list):
        for msg in chat_history:
            role = msg.get('role', '')
            if role in ['they', '商家', '用户']:
                content = msg.get('content', '')
                if content:
                    query_parts.append(content)
    return '\n'.join(query_parts)


def post_mtee_sec(sentence, timeout=300, srcId="123"):
        """
        过安全部绿网，带重试功能
        :return: 是否拦截
        """
        def _post_mtee_sec_internal(sentence, timeout, srcId):
            if not sentence:
                return False, False, False  # is_yellow, is_polit, has_error

            # hsf请求mt
            hsf_prod_config = {
                "method": "request",
                "paramTypes": ["java.lang.String", "java.util.Map"],
                "args": ["trip_kfzj_common_mtee_sns_unify_check",
                         {"class": "com.taobao.csi.common.core.domain.CsiObject", "businessName": "ali.china.trip_sqfw",
                          "gmtCreate": str(datetime.now()), "firstProductName": "kfzj", "srcId": srcId,
                          "csiTexts": [{"content": sentence}]}],
                "hsfMeta": {"interfaceName": "com.alibaba.security.tenant.common.service.RequestService",
                            "version": "1.0.0_content",
                            "group": "HSF",
                            "timeout": timeout
                            }
            }
            response = hsf_tpp(hsf_prod_config)

            is_yellow, is_polit = False, False
            has_error = False
            try:
                if response is None:
                    has_error = True
                    return is_yellow, is_polit, has_error
                    
                content_json = json.loads(json.dumps(response))
                result = []
                if "riskTypeNameList" in content_json.keys():
                    result = content_json['riskTypeNameList']
                if "色情" in result:
                    is_yellow = True  
                if "涉政" in result or "非法政治" in result:
                    is_polit = True 

                if "result" in content_json.keys():
                    if content_json['result'] not in ["1", "3"]:
                        is_yellow = False
                        is_polit = False
            except json.JSONDecodeError as e:
                print(f"JSON 解码错误: {e}")
                is_polit = True
                has_error = True
            except Exception as e:
                print(f"Mtee result error: {e}")
                is_polit = True
                has_error = True
            return is_yellow, is_polit, has_error

        # 第一次调用
        is_yellow, is_polit, has_error = _post_mtee_sec_internal(sentence, timeout, srcId)
        
        # 检查是否需要重试：有错误或者is_yellow或is_polit为True
        if has_error or is_yellow or is_polit:
            print(f"post_mtee_sec first call failed or flagged, retrying... (is_yellow: {is_yellow}, is_polit: {is_polit}, has_error: {has_error})")
            # 重试一次
            is_yellow, is_polit, has_error = _post_mtee_sec_internal(sentence, timeout, srcId)
            print(f"post_mtee_sec second call result (is_yellow: {is_yellow}, is_polit: {is_polit}, has_error: {has_error})")
        
        return is_yellow or is_polit or has_error


def hsf_tpp(hsf_request):
    try:
        future = hsf_generic_service.invoke_async(hsf_request)
        return future.result()
    except Exception as e:
        print(f"hsf_request error: {e}")
        return None
    
# --- AUDIO to PLAIN_TEXT conversion with logging ---
def convert_audio_to_plaintext(messages, field_name):
    for idx, msg in enumerate(messages):
        orig_type = getattr(msg, 'content_type', None) or getattr(msg, 'message_type', None)
        if orig_type == 'AUDIO':
            print(f"[AUDIO->PLAIN_TEXT][Before][{field_name}][{idx}] {msg}")
            if hasattr(msg, 'content_type'):
                msg.content_type = 'PLAIN_TEXT'
            if hasattr(msg, 'message_type'):
                msg.message_type = 'PLAIN_TEXT'
            print(f"[AUDIO->PLAIN_TEXT][After][{field_name}][{idx}] {msg}")
    return messages

def has_audio(messages):
    for msg in messages:
        orig_type = getattr(msg, 'content_type', None) or getattr(msg, 'message_type', None)
        if orig_type == 'AUDIO':
            return True
    return False

def normalize_content(content):
    """
    对字符串进行标准化处理，去除多余空格、换行符等。
    
    :param content: 原始字符串
    :return: 标准化后的字符串
    """
    # 去除首尾空白字符，并将所有换行符统一为 \n
    return " ".join(content.strip().split())

# 改进后的函数
def extract_messages_from_last_init(messages, init_content):
    """
    从 messages 中提取从 init_content 最后一次出现到最后的所有消息。
    如果init_content 在 messages 中不存在，则返回完整列表。
    
    :param messages: 消息列表。
    :param init_content: 初始化内容。
    :return: 从 INIT_CONTENT 最后一次出现到最后的消息列表。
    """
    # 初始化变量
    init_content_normalized = normalize_content(init_content)  # 标准化 init_content
    last_init_index = -1  # 记录 INIT_CONTENT 最后一次出现的索引

    print(f"标准化后的 INIT_CONTENT: '{init_content_normalized}'\n")

    # 遍历消息列表，找到 INIT_CONTENT 最后一次出现的位置
    for i, message in enumerate(messages):
        if hasattr(message, "content"):
            message_content_normalized = normalize_content(message.content)
            print(f"消息 {i} 的标准化内容: '{message_content_normalized}'")
            if message_content_normalized == init_content_normalized:
                last_init_index = i

    # 如果未找到 INIT_CONTENT，直接返回空列表
    if last_init_index == -1:
        return messages

    # 返回从最后一次出现 INIT_CONTENT 开始的所有消息
    return messages[last_init_index:]

def extract_conv(messages):
    all_messages = ""
    for message in messages:
        content = message.get('content') if isinstance(message, dict) else getattr(message, 'content', None)
        if not content:
            continue
        if isinstance(message, dict):
            role = message.get('role', '')
        else:
            role = getattr(message, 'role', '')
        if isinstance(message, ToolMessage):
            continue
        elif isinstance(message, HumanMessage):
            all_messages += "商家: " + content + "\n"
        elif isinstance(message, AIMessage):
            all_messages += "BD: " + content.strip("$") + "\n"
        elif role == 'they':
            all_messages += "商家: " + content + "\n"
        elif role:
            all_messages += "BD: " + content.strip("$") + "\n"
    return all_messages.strip()


def extract_conv_from_input(messages: list):
    all_messages = ""
    try:
        for message in messages:
            content = message.get('content') if isinstance(message, dict) else getattr(message, 'content', None)
            if not content:
                continue
            role = message.get('role', '') if isinstance(message, dict) else getattr(message, 'role', '')
            if role in ['they', 'user', '商家', '用户']:
                all_messages = all_messages + "商家: " + content + "\n"
            elif role == 'assistant' and 'tool_calls' not in message:
                all_messages = all_messages + "BD: " + content  + "\n"
    except Exception as e:
        logging.error(e)
    return all_messages


def extract_conv_list_from_input(messages: list):
    # 把各种来源、格式不一的消息，统一转换成 OpenAI ChatCompletion API 风格的list(dict)
    all_messages = []
    try:
        for message in messages:
            content = message.get('content') if isinstance(message, dict) else getattr(message, 'content', None)
            if not content:
                continue
            role = message.get('role', '') if isinstance(message, dict) else getattr(message, 'role', '')
            if role in ['用户', 'they', '商家', 'user']:
                all_messages.append({"role": "user", "content": content})
            else:
                all_messages.append({"role": "assistant", "content": content})
    except Exception as e:
        logging.error(e)
    return all_messages

# 一个生成uuid的函数
def generate_uuid():
    import uuid
    return str(uuid.uuid4())


def get_current_date(time_format="%Y-%m-%d 00:00:00"):
    # 获取当前日期时间
    today = datetime.now()
    # 格式化为字符串（例如 "2025-03-19 00:00:00"）
    formatted_date = today.strftime(time_format)
    return formatted_date