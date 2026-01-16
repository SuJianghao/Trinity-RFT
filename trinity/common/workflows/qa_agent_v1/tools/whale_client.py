# -*- coding: utf-8 -*-
"""
@Time ： 2025/3/25 19:39
@Auth ： guangling
@File ：whale_client.py
@IDE ：PyCharm
"""
import sys
sys.path.insert(0, "/home/sujianghao.sjh/general")
from bot.whale_client import WHALE_API_KEY
import time
import os
from trinity.config import SYSTEM_PROMPTS
from trinity.config.log_config import sla_monitor

# -*- coding: utf-8 -*-
"""
    Created  by yuming at 2024/12/27 00:11
    Copyright (c) 2010-present, ZheJiang Fliggy Co.,Ltd.
    Project Name: 
    Description: 
"""
import logging
from typing import Dict
from whale import TextGeneration
import requests
import json
# from trinity.common.workflows.qa_agent.reward.llm_judge import API_KEY



class WhaleClient():
    def __init__(self):
        self.text_generation = TextGeneration()
        self.text_generation.set_api_key(key=os.environ.get("WHALE_API_KEY"), base_url=os.environ.get("WHALE_BASE_URL")) # CO4RO3RXOU
        print(f'工具调用whale client初始化成功. apikey={os.environ.get("WHALE_API_KEY")}. base_url={os.environ.get("WHALE_BASE_URL")}')


    def invoke_until_success(
        self,
        prompt='',
        history=[],
        image_url=None,
        messages=None,
        model_name='qwen_2_5_72b_multiple_intent_zkc',
        stream=False,
        adapter_name='',
        retry_interval=3,
        max_retry=10,
        **kwargs
    ):
        """
        调用 invoke，直到返回非 None 或达到最大重试次数。
        :param retry_interval: 重试间隔秒
        :param max_retry: 最大重试次数（超过后直接返回 None）
        :return: invoke 的返回值（Whale Response 对象）或 None
        """
        retry_count = 0
        last_exception = None
        while retry_count < max_retry:
            try:
                result = self.invoke(
                    prompt=prompt,
                    history=history,
                    image_url=image_url,
                    messages=messages,
                    model_name=model_name,
                    stream=stream,
                    adapter_name=adapter_name,
                    **kwargs
                )
                if result is not None:  # invoke 成功
                    return result
                else:
                    logging.warning(
                        f"[module_name={kwargs.get('module_name')}][invoke_until_success] 调用返回 None，重试中... ({retry_count+1}/{max_retry})"
                    )
            except Exception as e:
                last_exception = e
                logging.error(
                    f"[module_name={kwargs.get('module_name')}][invoke_until_success] 调用异常：{e}，重试中... ({retry_count+1}/{max_retry})"
                )
            retry_count += 1
            if retry_count < max_retry:
                time.sleep(retry_interval)

        # 达到最大重试次数
        logging.error(
            f"[module_name={kwargs.get('module_name')}][invoke_until_success] 达到最大重试次数 {max_retry}，仍无结果。image_url: {image_url!r}, Prompt: {prompt!r}"
        )
        if last_exception:
            logging.exception(last_exception)
        return None


    def invoke(self, prompt='', history=[], image_url=None, messages = None, model_name='qwen_2_5_72b_multiple_intent_zkc', stream=False, adapter_name='', **kwargs):
        """
        args:
            url: 需要访问的url
            data: post data，字典格式
            headers: headers，字典格式
            timeout: 超时时间

        return:
            正常 —— JSON str
            异常 —— None
        """
        start_time = time.time()
        if kwargs.get('enable_thinking'):
            extend_fields = {"chat_template_kwargs": {"enable_thinking": True}}
        else:
            extend_fields = {"chat_template_kwargs": {"enable_thinking": False}}
        if adapter_name != '':
            extend_fields['adapter_name'] = adapter_name
        if kwargs.get('task_id'):
            extend_fields['task_id'] = kwargs.get('task_id')
        if not messages:
            if not history:
                if image_url:
                    messages = [{"role": "user", 
                                "content": [
                                            {
                                                "type": "text",
                                                "text": prompt
                                            },
                                            {
                                                "type": "image_url",
                                                "image_url": {
                                                "url": image_url
                                                }
                                            }
                                            ]
                                    }
                                ]
                else:
                    messages = [
                        {"role": "user", "content": prompt}
                    ]
            else:
                messages = []
                for item in history:
                    messages += [
                        {"role": "user", "content": item[0]},
                        {"role": "assistant", "content": item[1]}
                    ]
                messages.append({"role": "user", "content": prompt})

        if stream:
            return self.stream(prompt, history, messages, model_name, **kwargs)
        #print(f"messages:{messages}")
        try:
            response = self.text_generation.chat(
                model=model_name,
                messages=messages,
                timeout=60,
                temperature=kwargs.get('temperature', 0.8),
                top_p=kwargs.get('top_p', 0.8),
                extend_fields=extend_fields if extend_fields else {}
            )
            content = response.choices[0].message.content
            cur_custom_info = {"input": messages, "output": content, 'model_name': model_name}
            sla_monitor(logger=logging.getLogger('model_logger'), app_id=kwargs.get('app_id'),
                        module_name=kwargs.get('module_name'), request_id=kwargs.get('request_id'),
                        rt="{:.2f}".format(time.time() - start_time),
                        status='Y',
                        trace_id=kwargs.get('trace_id'),
                        session_id=kwargs.get('unique_id'), custom_info=cur_custom_info)
            return response
        except Exception as e:
            cur_custom_info = {"input": messages, "output": '', 'model_name': model_name, 'error': str(e)}
            sla_monitor(logger=logging.getLogger('model_logger'), app_id=kwargs.get('app_id'),
                        module_name=kwargs.get('module_name'), request_id=kwargs.get('request_id'),
                        rt="{:.2f}".format(time.time() - start_time),
                        status='N',
                        trace_id=kwargs.get('trace_id'),
                        session_id=kwargs.get('unique_id'), custom_info=cur_custom_info)
            return None

    def stream(self, prompt='', history=[], messages=None, model_name='qwen_2_5_72b_multiple_intent_zkc', adapter_name='', **kwargs):
        start_time = time.time()
        if kwargs.get('enable_thinking'):
            extend_fields = {"chat_template_kwargs": {"enable_thinking": True}}
        else:
            extend_fields = {"chat_template_kwargs": {"enable_thinking": False}}
        if adapter_name != '':
            extend_fields['adapter_name'] = adapter_name
        if kwargs.get('task_id'):
            extend_fields['task_id'] = kwargs.get('task_id')
        if not messages:
            if not history:
                messages = [
                    {"role": "user", "content": prompt}
                ]
            else:
                messages = []
                for item in history:
                    messages += [
                        {"role": "user", "content": item[0]},
                        {"role": "assistant", "content": item[1]}
                    ]
                messages.append({"role": "user", "content": prompt})

        try:
            for chunk in self.text_generation.chat(
                model=model_name,
                messages=messages,
                timeout=60,
                stream=True,
                temperature=kwargs.get('temperature', 0.8),
                top_p=kwargs.get('top_p', 0.8),
                extend_fields=extend_fields if extend_fields else {}
            ):

                yield chunk
            cur_custom_info = {"input": messages, "output": chunk, 'model_name': model_name}
            sla_monitor(logger=logging.getLogger('model_logger'), app_id=kwargs.get('app_id'),
                        module_name=kwargs.get('module_name'), request_id=kwargs.get('request_id'),
                        rt="{:.2f}".format(time.time() - start_time),
                        status='Y',
                        trace_id=kwargs.get('trace_id'),
                        session_id=kwargs.get('unique_id'), custom_info=cur_custom_info)
        except Exception as e:
            cur_custom_info = {"input": messages, "output": '', 'model_name': model_name, 'error': str(e)}
            sla_monitor(logger=logging.getLogger('model_logger'), app_id=kwargs.get('app_id'),
                        module_name=kwargs.get('module_name'), request_id=kwargs.get('request_id'),
                        rt="{:.2f}".format(time.time() - start_time),
                        status='N',
                        trace_id=kwargs.get('trace_id'),
                        session_id=kwargs.get('unique_id'), custom_info=cur_custom_info)
            raise e

if __name__ == '__main__':
    whale_client = WhaleClient()
    for i in range(100):
        test_input = """BD: 飞猪的新活动来啦，到手价95折，流量翻倍。
                    商家: 这个到手价有点低啊。
                    BD: 但可以增加流量哦。
                    商家: 那我先试试。
                    BD: 好的，我给你报名了可以吗
                    商家: 可以"""
        prompt = SYSTEM_PROMPTS["SHUNT_PROMPT"].format(conv_history=test_input,cur_conv="可以")
        result = whale_client.invoke(prompt=prompt, module_name='', model_name='Qwen2_5-14B-Instruct', app_id='',
                                     request_id='', unique_id='')
        print(result.choices[0].message.content)
        time.sleep(0.5)