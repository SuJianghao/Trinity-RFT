# -*- coding: utf-8 -*-
"""
@Time ： 2025/3/17 21:45
@Auth ： guangling
@File ：tpp_client.py
@IDE ：PyCharm
"""
import json
import urllib.request
from trinity.config.log_config import sla_monitor
import time


from pyosr.sdk import http_service
import logging

from pyosr.sdk.env_init import Env


class TPPClient:
    def __init__(self, url='http://tppwork.taobao.com/pyinfer_share_pre/api/v1/inference/sync', vipdomain='pyinfer-gateway-fliggy.pre', domainType='Vipserver',
                 headers=None):
        if headers is None:
            headers = {'Content-Type': 'application/json'}
        self.vipdomain = vipdomain
        self.domainType = domainType
        self.headers = headers
        self.url = url

    def invoke_service(self, body, **kwargs):
        start_time = time.time()
        try:
            # if Env.current:
            #     intent_list = self.vipserver_access_tpp_model(body, **kwargs)
            # else:
            #     intent_list = self.http_access_tpp_model(body)
            intent_list = self.http_access_tpp_model(body)
            cur_custom_info = f"response:{intent_list}"
            sla_monitor(logger=logging.getLogger('model_logger'), app_id=kwargs.get('app_id'),
                        module_name="tpp client", request_id=kwargs.get('request_id'),
                        rt="{:.2f}".format(time.time() - start_time),
                        status='Y',
                        trace_id=kwargs.get('trace_id'),
                        session_id=kwargs.get('unique_id'), custom_info=cur_custom_info)
        except Exception as e:
            logging.error(msg=str(e))
            cur_custom_info = f"err:{e}"
            sla_monitor(logger=logging.getLogger('model_logger'), app_id=kwargs.get('app_id'),
                        module_name="tpp client", request_id=kwargs.get('request_id'),
                        rt="{:.2f}".format(time.time() - start_time),
                        status='N',
                        trace_id=kwargs.get('trace_id'),
                        session_id=kwargs.get('unique_id'), custom_info=cur_custom_info)
            return None
        return intent_list

    def http_access_tpp_model(self, body, **kwargs):
        try:
            logging.info(f"intent_tpp in http_access {self.url}")
            data = body

            encoded_data = bytes(json.dumps(data), 'utf8')
            request = urllib.request.Request(self.url, encoded_data, self.headers, method='POST')
            with urllib.request.urlopen(request, timeout=kwargs.get("timeout", 300000)) as response:
                if response.getcode() != 200:
                    return None
                # 将响应内容转换为字符串
                text = response.read().decode('utf-8')
                return json.loads(text)
        except Exception as e:
            logging.error(msg=str(e))
            return None

    def vipserver_access_tpp_model(self, body, **kwargs):
        try:
            vipdomain = self.vipdomain.replace(".pre", ".online") if Env.current == Env.prod else self.vipdomain
            logging.info(f"intent_tpp in gateway_access {vipdomain}")
            data = body
            encoded_data = json.dumps(data)
            http_request = {
                "timeout": kwargs.get("timeout", 300000),
                "domain": vipdomain,
                "domainType": self.domainType,
                "path": "/api/v1/inference/sync",
                "encoding": "UTF-8",
                "eagleEyeFix": True,
                "body": encoded_data,
                "headers": self.headers
            }
            http_future = http_service.do_post(http_request)
            http_response = http_future.result(timeout_ms=kwargs.get("timeout", 5000))
            return json.loads(http_response["content"])
        except Exception as e:
            logging.error(msg=str(e))
            return None

if __name__ == '__main__':
    tpp_client = TPPClient()
    test_body = {'appId': 48508, 'accessId': 'im_attract_business_test_0318_23', 'bizCode': 'im_attract_business',
     'serviceType': 'im_attract_business', 'config': {'requestTimeoutMs': 10000},
     'request': {'activityIdentifier': 'gltest', 'subActivityIdentifier': 'ttth',
                 'faqType': 'activityInfo', 'curQuery': [
             {'chat_type': '在线', 'content': '账号密码忘了', 'create_time': '2025-04-16 11:31:46',
              'message_id': '113132681292900', 'message_status': 'UNREAD', 'message_type': 'PLAIN_TEXT',
              'nickname': '剑寒托管测试账号', 'raw_content': '{"text":"行"}', 'role': '用户', 'tag': '正常对话',
              'session_id': 'new_2503145b8lnlrASo_rK2gAXzvKhA', 'session_type': 'HUMAN'}], 'role': 'BD',
                 'chat_history': [{'role': 'robot',
                                   'text': 'https://image-training-data.oss-cn-hangzhou.aliyuncs.com/yunling/IMG_4436.JPG?x-oss-date=20250416T033143Z&x-oss-expires=6000&x-oss-signature-version=OSS4-HMAC-SHA256&x-oss-credential=LTAI5tJGHBgWLs6e48h3GAFw%2F20250416%2Fcn-hangzhou%2Foss%2Faliyun_v4_request&x-oss-signature=2d465f61d81e52ef9426ab849fe3e13a5eb4abf758071a1e9636186d094b8d52'},
                                  {'role': 'robot',
                                   'text': '五一期间预定怎么样了，上面的是现在平台主推活动，预计可以提升15%的流量，给你也报上吧？'}]}}
    result = tpp_client.invoke_service(body=test_body)
    print(result)
