# -*- coding: utf-8 -*-
"""
@Time ： 2025/3/19 19:18
@Auth ： ruizhe
@File ：invoice_file_valid_check.py
@IDE ：PyCharm
"""
import json
import time
import re
from openai import OpenAI
from trinity.config.log_config import sla_monitor, logging
from trinity.config import SYSTEM_PROMPTS
#from langchain_core.tools import tool
#from schemas import ImageUnderstandingSchema
from trinity.common.workflows.qa_agent.tools.whale_client import WhaleClient
from trinity.common.workflows.qa_agent.tools.helpers import extract_conv_from_input
from trinity.common.workflows.qa_agent.tools import logging
logger = logging.getLogger('model_logger')

whale_client = WhaleClient()

def classify_image(url, config, **kwargs):
    """调用API进行图片理解"""
    try:
        answer_content = ""
        reasoning_content = ""  # 存储模型的思考过程
        chat_history = extract_conv_from_input(config['configurable'].get('chat_history', ))
        current_message = extract_conv_from_input(config['configurable'].get('current_message', ))
        current_message = re.sub(r'(https?|ftp)://\S+|www\.\S+', '', current_message)
        current_message = current_message.strip()
        logging.info(f"[classify_image] called with url: {url}, type: {type(url)}")
        
        prompt = SYSTEM_PROMPTS["IMAGE_PROMPT"].format(conv_history=chat_history, cur_conv=current_message)
        #print(f'图片理解prompt={prompt}')

        result = whale_client.invoke_until_success(prompt=prompt, image_url=url, module_name='image_understanding', app_id=kwargs.get('app_id'), model_name='Qwen2.5-VL-7B-Instruct', enable_thinking=True,
                                 request_id=kwargs.get('request_id'), unique_id=kwargs.get('unique_id'), retry_interval=2, max_retry=5)
        answer_content = result.choices[0].message.content
        print(f'图片理解answer={answer_content}')
        logging.info(f"MODEL INFO - image_understanding. answer: {answer_content} traceId {result.extend_fields.get('traceId')}")
        return answer_content, reasoning_content
    except Exception as e:
        # 如果工具调用失败，则返回无效
        logging.error(f"MODEL ERROR - image_understanding. ERROR: {e}")
        answer_content = "图片理解失败，工具暂时不可用"
        reasoning_content = f"MODEL ERROR - image_understanding. ERROR: {e}"
        return answer_content, reasoning_content


def image_understanding(config, image_url: str):
    """
    对图片进行理解，判断图片的含义以及商家发送图片可能需要的帮助。调用时需要传入image_url。
    """
    try:
        start_time = time.time()
        cur_result = 'TOOL ERROR'
        cur_custom_info = {'input': image_url, 'output': ''}
        logging.info(f"[image_understanding] called, image_url={image_url}, type={type(image_url)}")
        result, reasoning = classify_image(image_url, config)
        logging.info(f"[image] classify_image returned: result={result}, reasoning={reasoning}")
        cur_result = result
        cur_custom_info['output'] = result
        return cur_result
    except Exception as e:
        logging.error(f"[image_understanding] Exception: {e}")
        cur_result = f'图片理解失败，工具暂时不可用: {e}'
        cur_custom_info['output'] = cur_result
        return f'处理失败: {e}'

    finally:
        sla_monitor(logger=logging.getLogger('service_logger'), app_id=config['configurable'].get('app_id'),
                    module_name='image_understanding', request_id=config['configurable'].get('request_id'),
                    rt=int((time.time() - start_time) * 1000),
                     status='Y' if cur_result != "TOOL ERROR" else 'N',
                    trace_id=config['configurable'].get('trace_id'),
                    session_id=config['configurable'].get('unique_id'), custom_info=cur_custom_info)