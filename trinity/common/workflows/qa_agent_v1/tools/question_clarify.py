# -*- coding: utf-8 -*-
"""
@Time ： 2025/3/19 19:18
@Auth ： ruizhe
@File ：question_clarify.py
@IDE ：PyCharm
"""
import json
import time
from openai import OpenAI
from trinity.config.log_config import sla_monitor
from trinity.config import SYSTEM_PROMPTS
from trinity.common.workflows.qa_agent.tools import logging

from trinity.common.workflows.qa_agent.tools.whale_client import WhaleClient
from trinity.common.workflows.qa_agent.tools.helpers import extract_conv_from_input, remove_emoji_v1
from typing import Dict


logger = logging.getLogger('model_logger')

whale_client = WhaleClient()


def number_to_letter(number, case='lower'):
    """
    将数字转换为对应的英文字母。
    参数：
        number: 正整数（1-26）。
        case: 字母大小写，默认为 'upper'（大写），可选 'lower'（小写）。
    输出：对应的英文字母。
    """
    if 1 <= number <= 26:
        if case == 'upper':
            return chr(ord('A') + number - 1)
        elif case == 'lower':
            return chr(ord('a') + number - 1)
        else:
            return "无效的 case 参数，请使用 'upper' 或 'lower'"
    else:
        return "输入数字应在 1 到 26 之间"
    
def build_faq_block(result_list):
    block = ""
    for i, knowledge in enumerate(result_list or []):
        title = knowledge.get('title', '')
        category_name_path = knowledge.get('featureMap', {}).get('categoryNamePath', '')
        question_list = knowledge.get('simqList', [])
        questions = "\n".join([number_to_letter(i+1) + ". " + q.get('content', '') for i, q in enumerate(question_list)])
        answer_list = knowledge.get('answerList', [])
        answers = ""
        for j, answer in enumerate(answer_list):
            if 'contentList' in answer and len(answer['contentList']) > 1:
                content = [item.get('content', '') for item in answer['contentList']]
                content_str = '["' + '", "'.join(str(item) for item in content) + '"]'
                answers += f"{number_to_letter(j+1)}. {content_str}\n"
            else:
                content = answer.get('plainText', '')
                answers += f"{number_to_letter(j+1)}. {content}\n"
        if answer_list:
            content = answer_list[0].get('content', '')
            if isinstance(content, list):
                content = ', '.join(str(item) for item in content)
        block += f"{i+1}. 知识标题: {title}\n 知识目录: {category_name_path}\n 类似问题：{questions}\n 备选答案: {answers}\n"
    return block

def clarify(current_message, chat_history, knowledge_block, config, **kwargs):
    """调用API进行问题澄清"""
    try:
        answer_content = ""
        reasoning_content = ""  # 存储模型的思考过程        
        messages = [{"role": "system", "content": SYSTEM_PROMPTS["QUESTION_CLARIFY_PROMPT"]}] + [{"role": "user", "content": f"#历史对话\n{chat_history}\n\n#检索出的知识\n{knowledge_block}\n\n#用户当前询问\n{current_message}"}]
        #print(f'澄清prompt={messages}')
        result = whale_client.invoke_until_success(
            messages=messages, 
            module_name='question_clarify', 
            app_id=kwargs.get('app_id'), 
            model_name='bd_ai_qwen_235b_a22b_cloud', 
            # adapter_name='online_infer',
            request_id=kwargs.get('request_id'), 
            unique_id=kwargs.get('unique_id'), 
            retry_interval=2, 
            max_retry=5
        )
        
        answer_content = result.choices[0].message.content
        print(f'question_clarify answer={answer_content}')
        logger.info(f"MODEL INFO - question_clarify answer: {answer_content} traceId {result.extend_fields.get('traceId')}")
        # remove emoji
        # answer_content = remove_emoji_v1(answer_content)
        # logger.info(f"[clarify_question] answer_content emoji removed: {answer_content}")
        return answer_content, reasoning_content
    except Exception as e:
        # 如果工具调用失败，则返回无效
        logger.error(f"MODEL ERROR - question_clarify. ERROR: {e}")
        answer_content = "问题澄清失败，工具暂时不可用,whale_client.invoke failed"
        reasoning_content = f"MODEL ERROR - question_clarify. ERROR: {e}"
        return answer_content, reasoning_content


def question_clarify(config: Dict, knowledge_block: str):
    """
    当用户的问题模糊不明确的时候，需要调用这个工具，结合知识库信息帮助理解模糊或不完整的问题，给出合适的参考追问。
    """
    try:
        logger.info(f"[question_clarify] called")
        start_time = time.time()
        cur_result = 'TOOL ERROR'
        current_message = extract_conv_from_input(config['configurable'].get('current_message', ))
        logger.info("current_message: ", current_message)
        chat_history = extract_conv_from_input(config['configurable'].get('chat_history', )).replace("BD", "客服")
        logger.info("chat_history: ", chat_history)
        #knowledge_list = state.get('knowledge_list', [])
        #logger.info("knowledge_list: ", knowledge_list)
        #knowledge_block = build_faq_block(knowledge_list)
        logger.info("knowledge_block: ", knowledge_block)
        logger.info(f"[question_clarify] called, current_message={current_message}, chat_history={chat_history}, knowledge_block={knowledge_block}")
        cur_custom_info = {'input': {'current_message': current_message, chat_history: chat_history, 'knowledge_block': knowledge_block}, 'output': ''}

        result, reasoning = clarify(
            current_message,
            chat_history,
            knowledge_block, 
            config,
            app_id=config['configurable'].get('app_id'),
            request_id=config['configurable'].get('request_id'),
            unique_id=config['configurable'].get('unique_id')
        )
        
        logger.info(f"[question_clarify] clarify_question returned: result={result}, reasoning={reasoning}")
        cur_result = result
        cur_custom_info['output'] = result
        return cur_result
        
    except Exception as e:
        logger.error(f"[question_clarify] Exception: {e}")
        cur_result = f'问题澄清失败，工具暂时不可用: {e}'
        cur_custom_info['output'] = cur_result
        return f'处理失败: {e}'

    finally:
        sla_monitor(
            logger=logging.getLogger('service_logger'), 
            app_id=config['configurable'].get('app_id'),
            module_name='question_clarify', 
            request_id=config['configurable'].get('request_id'),
            rt=int((time.time() - start_time) * 1000),
            status='Y' if cur_result != "TOOL ERROR" else 'N',
            trace_id=config['configurable'].get('trace_id'),
            session_id=config['configurable'].get('unique_id'), 
            custom_info=cur_custom_info
        )