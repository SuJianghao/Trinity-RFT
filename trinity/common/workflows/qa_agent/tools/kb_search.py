# -*- coding: utf-8 -*-
"""
    Created  by yuming at 2025/05/15 21:06
    Copyright (c) 2010-present, ZheJiang Fliggy Co.,Ltd.
    Project Name: 
    Description: 
"""
# python -m trinity.common.workflows.qa_agent.tools.kb_search

import time
import json


from trinity.config.log_config import sla_monitor
# from tools import tool, InjectedState, RunnableConfig, Annotated, logging, KBSearchSchema
from trinity.common.workflows.qa_agent.tools.app_init import tpp_client
from trinity.common.workflows.qa_agent.tools.helpers import extract_conv, extract_conv_from_input, multi_round_query_text, unescape_unicode_if_needed
from trinity.common.workflows.qa_agent.tools.kb_client import KBClient
from trinity.common.workflows.qa_agent.tools import logging

logger = logging.getLogger('model_logger')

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
    
def faq_process(single_result, multi_result=[]):
    """
    处理知识库返回的结果
    """
    # 相似度分数取single_result最大
    max_score = 0.0
    for knowledge in (single_result or []):
        score = knowledge.get('score', 0.0)
        if score > max_score:
            max_score = score
    # 整理faq文本（single_result和multi_result都要用，single在前multi在后，去重）
    def get_knowledge_id(knowledge):
        # 可根据实际唯一性调整，优先用id，没有就用title
        return knowledge.get('id') or knowledge.get('title') or json.dumps(knowledge, sort_keys=True)
    seen = set()
    ordered_knowledges = []
    for k in (single_result or []) + (multi_result or []):
        kid = get_knowledge_id(k)
        if kid not in seen:
            seen.add(kid)
            ordered_knowledges.append(k)
    
    # 只取前5条知识传入RAG
    ordered_knowledges = ordered_knowledges[:5]
    def build_faq_block(result_list):
        block = "#常用Q&A#\n"
        for i, knowledge in enumerate(result_list or []):
            title = knowledge.get('title', '')
            category_name_path = knowledge.get('featureMap', {}).get('categoryNamePath', '')
            question_list = knowledge.get('simqList', [])
            questions = "\n".join([number_to_letter(i+1) + ". " + q.get('content', '') for i, q in enumerate(question_list)])
            answer_list = knowledge.get('answerList', [])
            answers = ""
            for j, answer in enumerate(answer_list):
                if 'contentList' in answer and len(answer['contentList']) > 1: # 判断逻辑有误
                    content = answer.get('plainText', '')
                    image_content = "\n".join([item.get('content', '') for item in answer['contentList'] if item.get('type', 'text') == 'image'])
                    answers += f"{number_to_letter(j+1)}. {content} [相关图片]({image_content})\n"
                else:
                    content = answer.get('plainText', '')
                    answers += f"{number_to_letter(j+1)}. {content}\n"
            if answer_list:
                content = answer_list[0].get('content', '')
                if isinstance(content, list):
                    content = ', '.join(str(item) for item in content)
            block += f"{i+1}. 知识标题: {title}\n 知识目录: {category_name_path}\n 类似问题：{questions}\n 备选答案: {answers}\n"
        return block
    faq = build_faq_block(ordered_knowledges)
    faq = faq.strip()
    #print(f"faq processed: {faq}")
    return faq, ordered_knowledges

def xbot_kb(query, request_id=1, faqType="generalFAQ", timeout=500, topK=10, roleplay_name="飞小猪", chat_scene="群聊", catIds=None):
    # logging.info(f"[DEBUG] faq_direct.xbot_kb called with topK={topK}\nCall stack:\n{''.join(traceback.format_stack(limit=5))}")
    return KBClient().search_kb(query=query, request_id=request_id, faqType=faqType, timeout=timeout, topK=topK, roleplay_name=roleplay_name, chat_scene=chat_scene, catIds=catIds)


def kb_search(config: dict, query: str):
    """
    调用知识库检索工具，根据query检索知识库，返回知识库中的相关知识，组成#常用Q&A#。调用时需要传入query，单次调用的query需要是原子query、满足不可拆分性。必须调用至少一次，否则会报错。复杂query的情况下，必须连续多次用原子query调用！
    """
    cur_custom_info = {'input': '', 'output': '', 'knowledge_list': []}
    cur_result = 'TOOL ERROR'
    start_time = time.time()
    try:
        cur_result = 'TOOL ERROR'
        start_time = time.time()
        logger.info(f"kb_search. query: {query} {type(query)} {len(query)}")
        query = unescape_unicode_if_needed(query)    # 如果是unicode，则中文转义
        logger.info(f"kb_search. query: {query} {type(query)} {len(query)}")
        cur_custom_info = {'input': query, 'output': '', 'knowledge_list': []}
        ordered_knowledges = []  # 初始化知识列表变量
        # 获取catIds参数
        catIds = config['configurable'].get('catIds', [])
        # 获取agent_name参数
        agent_name = config['configurable'].get('agent_name', 'generalQA')
        if agent_name is None:
            agent_name = 'generalQA'
            logger.warning("kb_search agent_name为空，使用默认值generalQA")
        # 获取faqType参数
        faqType = agent_name.replace('QA', 'FAQ')
        logger.info(f"kb_search. faqType: {faqType}")
        # 获取roleplay_name参数
        roleplay_name = config['configurable'].get('roleplay_name', '代操作机器人')
        logger.info(f"kb_search. roleplay_name: {roleplay_name}")
        # 获取chat_scene参数
        chat_scene = config['configurable'].get('chat_scene', '群聊')
        logger.info(f"kb_search. chat_scene: {chat_scene}")
        cur_custom_info['input'] = query
        logger.info(f"TOOL call - kb_search. input: {query} {type(query)} {len(query)}")  
        # 如果query为"DEFAULT",则使用默认的多路召回
        if "DEFAULT" in query:
            '''
            # 多路召回
            current_message = config['configurable'].get('current_message', [])
            request_id = config['configurable'].get('request_id', 123456)
            single_query = current_message[0].get('content', '') if current_message else ''
            # 根据fast参数调整topK值
            fast_mode = config['configurable'].get('fast', False)
            single_topK = 10 if fast_mode else 30  
            multi_topK = 5 if fast_mode else 5     
            single_result = xbot_kb(query=single_query, request_id=request_id, faqType=faqType, topK=single_topK, roleplay_name=roleplay_name, chat_scene=chat_scene, catIds=catIds)
            logger.info(f"single_query: {single_query}")
            logger.info(f"single_result: {single_result}")
            chat_history = config['configurable'].get('chat_history', [])
            multi_query = multi_round_query_text(current_message, chat_history)
            multi_result = xbot_kb(query=multi_query, request_id=request_id, faqType=faqType, topK=multi_topK, roleplay_name=roleplay_name, chat_scene=chat_scene, catIds=catIds) if multi_query else []
            logger.info(f"multi_query: {multi_query}")
            logger.info(f"multi_result: {multi_result}")
            result = (single_result or []) + (multi_result or [])
            logger.info(f"kb_search. 多路召回 result: {result}")
            processed_result, ordered_knowledges = faq_process(single_result, multi_result)
            '''
        # 如果query不为"DEFAULT",则直接使用传入的query做召回
        else:
            result = xbot_kb(query=query, request_id=config['configurable'].get('request_id', '111'), faqType=faqType, timeout=3000, topK=10, catIds=catIds, roleplay_name=roleplay_name)
            logger.info(f"kb_search. llm单路召回 result: {result}")
            processed_result, ordered_knowledges = faq_process(result)
        cur_custom_info['output'] = processed_result
        logging.info(f"TOOL call - kb_search. result: {processed_result}")
        cur_custom_info['knowledge_list'] = ordered_knowledges
        logging.info(f"TOOL call - kb_search. knowledge_list: {ordered_knowledges}")
        cur_result = processed_result if processed_result else '知识库中无知识'
        #logger.info(f"kb_search. state['messages'][-1].additional_kwargs['tool_calls']: {state['messages'][-1].additional_kwargs['tool_calls']}")

        return cur_result

    except Exception as e:
        logging.error(msg=f'TOOL ERROR - kb_search error: {str(e)}')
        cur_custom_info['error'] = str(e)
        cur_result = f'知识库中无知识: {e}'
        cur_custom_info['knowledge_list'] = []
        # 更新state
        return cur_result
    
    finally:
        sla_monitor(logger=logging.getLogger('service_logger'), app_id=config['configurable'].get('app_id'),
                     module_name='kb_search', request_id=config['configurable'].get('request_id'),
                     rt=int((time.time() - start_time) * 1000),
                     status='Y' if cur_result != "TOOL ERROR" else 'N',
                     trace_id=config['configurable'].get('trace_id'),
                     session_id=config['configurable'].get('unique_id'), custom_info=cur_custom_info)


if __name__ == '__main__':
    query = "密码忘了怎么办"
    result = xbot_kb(query=query, request_id=1, faqType="generalFAQ", timeout=3000, topK=10, roleplay_name='飞小猪', chat_scene='群聊', catIds=None) 
    print(result) 



