# -*- coding: utf-8 -*-
"""
@Time ： 2024/3/19
@File ：kb_client.py
"""

# python -m trinity.common.workflows.qa_agent.tools.kb_client

import json
import logging
import time
import requests
import traceback
logger = logging.getLogger('main_logger')
from pyosr.sdk import http_service
from pyosr.sdk.env_init import Env
Env.current = None
from pyosr.sdk import hsf_generic_service

class KBClient:
    def __init__(self, http_url='https://pre-cyberlife-base.fliggy.com/algo/knowledge/search', 
                 vipdomain='xbot-kb-gateway.pre', 
                 domainType='Vipserver',
                 headers=None,
                 faqType='generalFAQ'):
        if headers is None:
            headers = {'Content-Type': 'application/json'}
        self.vipdomain = vipdomain
        self.domainType = domainType
        self.headers = headers
        self.url = http_url
        self.faqType = faqType
        self.DEFAULT_CAT_IDS = {
            "generalFAQ": [100013630122],
            "fapiaoFAQ": [100013630139],
            "xinqianFAQ": [100013630458],
            "zhaoshangFAQ": [100013629974],
            "kucunFAQ": [100013630252],
            "jiageFAQ": [100013630251],
            "testFAQ": [100013630055]  # 测试知识库目录ID
        }
        # roleplay_name到side_catId的映射 单聊、群聊、EBK
        self.SIDE_CAT_IDS = {
            "飞小猪": {"单聊": [100013630181], "群聊": [100013630136]},
            "昭明": {"单聊": [100013630137], "群聊": [100013630137]},
            "太白": {"单聊": [100013630178], "群聊": [100013630178]},
            "商家小助理": {"EBK": [100013630181]},
        }

    def search_kb_until_success(
        self,
        query,
        faqType='generalFAQ',
        topK=1,
        timeout=5000,
        catIds=None,
        roleplay_name=None,
        retry_interval=1,
        max_retry=10,
        **kwargs
    ):
        """
        调用 search_kb, 直到结果非空才返回。
        :param retry_interval: 重试间隔（秒）
        :param max_retry: 最大重试次数，超过后直接返回空列表
        :return: knowledge_list
        """
        retry_count = 0

        while retry_count < max_retry:
            try:
                start_t = time.time()

                res = self.search_kb(
                    query=query,
                    faqType=faqType,
                    topK=topK,
                    timeout=timeout,
                    catIds=catIds,
                    roleplay_name=roleplay_name,  # 注意这里用的是 roleplay_name 而不是 robot_name，保持你原来的 search_kb 参数一致
                    chat_scene="群聊",         # 这里可按需要传
                    **kwargs
                )

                elapsed = round(time.time() - start_t, 3)  # 耗时秒

                if isinstance(res, list) and len(res) > 0:
                    #logger.info(f"[search_kb_until_success] 成功获取结果，耗时 {elapsed}s，query={query!r}")
                    return res
                else:
                    retry_count += 1
                    #logger.warning(f"[search_kb_until_success] 空结果，耗时 {elapsed}s，重试中... (第 {retry_count}/{max_retry} 次, query={query!r})")

            except Exception as e:
                retry_count += 1
                #logger.error(f"[search_kb_until_success] 异常：{e}, 重试中... (第 {retry_count}/{max_retry} 次, query={query!r})")

            time.sleep(retry_interval)

        logger.error(f"[search_kb_until_success] 达到最大重试次数 {max_retry}，仍无结果，query={query!r}")
        return []

    def search_kb(self, query, faqType='generalFAQ', topK=1, timeout=5000, roleplay_name="飞小猪", chat_scene="群聊", catIds=None, **kwargs):
        # logger.info(f"[DEBUG] search_kb called with topK={topK}, kwargs={kwargs}\nCall stack:\n{''.join(traceback.format_stack(limit=5))}")
        try:
            # 优先使用catIds参数
            if catIds is not None and isinstance(catIds, list) and len(catIds) > 0:
                use_catIds = catIds
            else:
                use_catIds = self.DEFAULT_CAT_IDS.get(faqType, self.DEFAULT_CAT_IDS['generalFAQ'])
            
            # 如果有roleplay_name，添加对应的side_catId
            if roleplay_name and roleplay_name in self.SIDE_CAT_IDS:
                side_catIds = self.SIDE_CAT_IDS[roleplay_name][chat_scene]
                use_catIds = use_catIds + side_catIds
                logger.info(f"Added side_catIds for roleplay_name '{roleplay_name}': {use_catIds}")
            
            knowledge_list = self.http_access_kb(query=query, catIds=use_catIds, timeout=timeout, topK=topK, **kwargs)
            '''
            if Env.current:
                knowledge_list = self.vipserver_access_kb(query=query, catIds=use_catIds, timeout=timeout, topK=topK, **kwargs)
            else:
                knowledge_list = self.http_access_kb(query=query, catIds=use_catIds, timeout=timeout, topK=topK, **kwargs)
            '''
            # knowledge_list = self.http_access_kb(query, catIds, timeout, **kwargs)
        except Exception as e:
            logger.error(msg=str(e))
            return []
        return knowledge_list

    def http_access_kb(self, query, catIds=None, topK=1, timeout=5000, **kwargs):
        # logger.info(f"[DEBUG] http_access_kb called with topK={topK}, kwargs={kwargs}\nCall stack:\n{''.join(traceback.format_stack(limit=5))}")
        try:
            logger.info(f"xbot kb in http_access {self.url}")
            # 优先使用catIds参数
            if catIds is not None and isinstance(catIds, list) and len(catIds) > 0:
                use_catIds = catIds
            else:
                faqType = kwargs.get('faqType')
                use_catIds = self.DEFAULT_CAT_IDS.get(faqType, self.DEFAULT_CAT_IDS['generalFAQ'])
                logger.info(f"Using catIds from faqType {faqType}: {use_catIds}")
            
            request_data = {
                "searchRequest": {
                    "tenantId": 329215001,
                    "libraryId": 1019,
                    "catIds": use_catIds or [],
                    "query": query,
                    "topK": topK,
                    "needReRank": False,
                    "retrieveType": "QQ",
                    "candidateThreshold": 0.6,
                    "modelNames": ["gte_1.5b"],
                    "reRankModel": "bge_m3"
                },
                "mainTaskId": 0
            }

            start = time.time()
            logger.info(f"xbot kb input (HTTP):{request_data}")
            response = requests.post(
                self.url,
                json=request_data,
                headers=self.headers,
                timeout=timeout
            )
            
            logger.info(f"HTTP Status Code: {response.status_code}")
            logger.info(f"HTTP Response Headers: {response.headers}")
            # logger.info(f"Raw Response Content: {response.text}")
            
            response_data = response.json()
            logger.info(f"xbot kb output (HTTP):{response_data}")
            logger.info(f"xbot kb used time: {time.time() - start}")

            if not response_data.get('success'):
                logger.error(f"HTTP request failed: {response_data.get('errorMsg')}")
                return []

            knowledge_list = response_data.get('data', {}).get('knowledgeResult', {}).get('gte_1.5b', [])
            if not knowledge_list:
                logger.error("No knowledge found in HTTP response")
                return []
            return knowledge_list

        except Exception as e:
            logger.error(f"Xbot KB HTTP request error: {e}")
            return []

    def vipserver_access_kb(self, query, catIds=None, topK=1, timeout=5000, **kwargs):
        # logger.info(f"[DEBUG] vipserver_access_kb called with topK={topK}, kwargs={kwargs}\nCall stack:\n{''.join(traceback.format_stack(limit=5))}")
        try:
            vipdomain = self.vipdomain.replace(".pre", ".online") if Env.current == Env.prod else self.vipdomain
            logger.info(f"xbot kb in gateway_access {vipdomain}")
            
            # 测试时用1，正式环境用request_id
            request_id = kwargs.get('request_id', 1)
            try:
                request_id = int(request_id)
            except:    
                request_id = 1

            # hsf请求xbot知识库 
            hsf_meta = {
                "interfaceName": "com.fliggy.alime.cyberlife.base.internal.client.algo.AlgoKnowledgeService",
                "version": "1.0.0",
                "group": "HSF",
                "timeout": timeout  #hsf服务超时设置，必填
            }
            # 优先使用catIds参数
            if catIds is not None and isinstance(catIds, list) and len(catIds) > 0:
                use_catIds = catIds
            else:
                faqType = kwargs.get('faqType')
                use_catIds = self.DEFAULT_CAT_IDS.get(faqType, self.DEFAULT_CAT_IDS['generalFAQ'])
                logger.info(f"Using catIds from faqType {faqType}: {use_catIds}")

            hsf_request = {
                "method": "searchKnowledge",
                "paramTypes": ["com.fliggy.alime.cyberlife.base.internal.client.algo.model.request.CyberKnowledgeSearchRequest"],
                "args": [{
                    "mainTaskId": request_id,
                    "searchRequest": {
                        "libraryId": 1019,  # 业务域 固定分配1019 智能bd
                        "tenantId": 329215001,  # 租户ID 国内酒店工作区
                        "query": query,
                        "topK": topK,
                        "catIds": use_catIds or [],
                        "candidateThreshold": 0.6,
                        "retrieveType": "QQ",
                        "modelNames": ["gte_1.5b"],
                        "needReRank": False,
                        "reRankModel": "bge_m3"
                    }
                }],
                "hsfMeta": hsf_meta
            }

            start = time.time()
            logger.info(f"xbot kb input (HSF):{hsf_request}")
            future = hsf_generic_service.invoke_async(hsf_request)
            response_data = future.result()
            logger.info(f"xbot kb output (HSF):{response_data}")
            logger.info(f"xbot kb used time: {time.time() - start}")



            if not response_data.get('success'):
                logger.error(f"HSF request failed: {response_data.get('errorMsg')}")
                return []

            knowledge_list = response_data.get('data', {}).get('knowledgeResult', {}).get('gte_1.5b', [])
            if not knowledge_list:
                logger.error("No knowledge found in HSF response")
                return []
            return knowledge_list

        except Exception as e:
            logger.error(f"Xbot KB HSF request error: {e}")
            return None

if __name__ == '__main__':
    kb_client = KBClient()
    test_query = "密码忘了怎么办"
    result = kb_client.search_kb(query=test_query, faqType="generalFAQ", request_id=1)
    print(result) 