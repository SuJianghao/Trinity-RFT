"""
所有llm judge组件的实现

MU9VBW6454
Y61TO4SIVM
2EONP4Z48V

WHALE_API_KEY=FLG36CG3AL python -m trinity.common.rewards.qa_agent_reward.llm_judge
"""

import sys
sys.path.insert(0, "/home/sujianghao.sjh/general")

import re
import os
import math
from functools import partial
from typing import List, Dict
from trinity.common.rewards.qa_agent_reward.config import (DEFAULT_ANSWERS_BY_ROLEPLAY, 
can_answer_sys_pt, can_answer_usr_pt, bd_prefer_sys_pt, 
bd_prefer_usr_pt, huanjue_sys_pt, huanjue_usr_pt, bd_prefer_0_1_sys_pt, bd_prefer_0_1_usr_pt)
from bot.whale_client import whale_model 
from bot.openai_client import openai_model
from trinity.common.rewards.qa_agent_reward.utils import get_query_from_msg_list, get_all_knowledge_block, build_conv, get_image, get_clarify, get_title_content
from trinity.public_scr.utils import get_mode
from scipy.special import expit

# 获取环境变量
# EVAL_CLIENT = os.environ.get("EVAL_CLIENT") #'whale'
# EVAL_MODEL_NAME= os.environ.get("EVAL_MODEL_NAME")
# QPS = os.environ.get("EVAL_QPS")
# EVAL_CLIENT = 'whale'
# EVAL_MODEL_NAME= 'Qwen3-235B-A22B-Instruct-2507'
# QPS = 5
# TEMPERATURE=1.5
# TOP_P=1
#API_KEY = os.environ.get("WHALE_API_KEY")
whale_client = whale_model() # Qwen3-235B-A22B-Instruct-2507   bd_ai_qwen_235b_a22b_cloud
openai_client = openai_model()


def is_tool_info_can_answer(msg_list: List[Dict], **kwargs) -> bool:
    """工具返回信息是否可以回答问题
    能：返回是
    不能：返回否
    """
    if 'gpt' in kwargs.get('model_name'):
      eval_client = openai_client
    else:
      eval_client = whale_client
    
    MODEL_NAME = kwargs.get('model_name')
    QPS = kwargs.get('qps')
    N = kwargs.get('n', 1)
    TEMPERATURE = kwargs.get('temperature', 1)
    TOP_P = kwargs.get('top_p', 0.8)

    def validate_func(content: str):
        ans = False
        allowed_grades = ['是', '否']
        grades_pattern = "|".join(map(re.escape, allowed_grades))
        # 允许形式： 直接输出等级 / <评估等级>: 等级 / <结果>: 等级 / <XXX>: 等级
        pattern = rf"(?:<[^>]*>\s*[:：]?\s*)?({grades_pattern})"
        match = re.search(pattern, content)
        if match:
            candidate = match.group(1)
            if candidate in allowed_grades:  # 在允许的等级范围内
                #print(f"[DEBUG] 校验成功: {candidate}")
                return candidate
        #print(f"[DEBUG] 校验失败: {content}")
        return False

    knowledge = get_all_knowledge_block(msg_list)
    query = get_query_from_msg_list(msg_list)
    pt_list = [
        [
            {
                'role': 'system',
                'content': can_answer_sys_pt
            },
            {
                'role': 'user',
                'content': can_answer_usr_pt.format(
                    query=query,
                    kb=knowledge
                )
            }
        ]
    ]
    #print(pt_list)

    exec_func = partial(eval_client.invoke_until_pattern, validate_process_func=validate_func)
    eval_ans_list = eval_client.batch_generate_with_func(
        message_list=pt_list, 
        n=N, 
        qps=QPS, 
        exec_func=exec_func,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        model_name=MODEL_NAME
        )
    
    return eval_ans_list[0]['output']


def bd_data_judge(msg_list: List[Dict], bd_prefer: str, allowed_grades: List[str], **kwargs) -> List[str]:
    """
    基于BD推荐话术对模型回答进行评估
    """
    if 'gpt' in kwargs.get('model_name'):
      eval_client = openai_client
    else:
      eval_client = whale_client
    
    MODEL_NAME = kwargs.get('model_name')
    QPS = kwargs.get('qps')
    N = kwargs.get('n', 1)
    TEMPERATURE = kwargs.get('temperature', 1)
    TOP_P = kwargs.get('top_p', 0.8)

    def validate_func(content: str):
        ans = False
        nonlocal allowed_grades
        # allowed_grades = ['好', '中', '差']
        grades_pattern = "|".join(map(re.escape, allowed_grades))
        # 允许形式： 直接输出等级 / <评估等级>: 等级 / <结果>: 等级 / <XXX>: 等级
        pattern = rf"(?:<[^>]*>\s*[:：]?\s*)?({grades_pattern})"
        match = re.search(pattern, content)
        if match:
            candidate = match.group(1)
            if candidate in allowed_grades:  # 在允许的等级范围内
                #print(f"[DEBUG] 校验成功: {candidate}")
                return candidate
        #print(f"[DEBUG] 校验失败: {content}")
        return False

    query = get_query_from_msg_list(msg_list)
    model_answer = msg_list[-1].get("content", "")
    pt_list = [
        [
            {
                'role': 'system',
                'content': bd_prefer_sys_pt
            },
            {
                'role': 'user',
                'content': bd_prefer_usr_pt.format(
                    query=query,
                    predict=model_answer,
                    ground_truth=bd_prefer
                )
            }
        ]
    ]

    exec_func = partial(eval_client.invoke_until_pattern, validate_process_func=validate_func)
    eval_ans_list = eval_client.batch_generate_with_func(
        message_list=pt_list, 
        n=N, 
        qps=QPS, 
        exec_func=exec_func,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        model_name=MODEL_NAME
        )
    
    return eval_ans_list[0]['output']



def bd_data_judge_0_1(msg_list: List[Dict], bd_prefer: str, allowed_grades: List[str], **kwargs) -> List[str]:
    """
    基于BD推荐话术对模型回答进行评估,0-1 reward
    """
    if 'gpt' in kwargs.get('model_name'):
      eval_client = openai_client
    else:
      eval_client = whale_client
    
    MODEL_NAME = kwargs.get('model_name')
    QPS = kwargs.get('qps')
    N = kwargs.get('n', 1)
    TEMPERATURE = kwargs.get('temperature', 1)
    TOP_P = kwargs.get('top_p', 0.8)

    def validate_func(content: str):
        ans = False
        nonlocal allowed_grades
        # allowed_grades = ['好', '中', '差']
        grades_pattern = "|".join(map(re.escape, allowed_grades))
        # 允许形式： 直接输出等级 / <评估等级>: 等级 / <结果>: 等级 / <XXX>: 等级
        pattern = rf"(?:<[^>]*>\s*[:：]?\s*)?({grades_pattern})"
        match = re.search(pattern, content)
        if match:
            candidate = match.group(1)
            if candidate in allowed_grades:  # 在允许的等级范围内
                #print(f"[DEBUG] 校验成功: {candidate}")
                return candidate
        #print(f"[DEBUG] 校验失败: {content}")
        return False

    query = get_query_from_msg_list(msg_list)
    model_answer = msg_list[-1].get("content", "")
    pt_list = [
        [
            {
                'role': 'system',
                'content': bd_prefer_0_1_sys_pt
            },
            {
                'role': 'user',
                'content': bd_prefer_0_1_usr_pt.format(
                    query=query,
                    predict=model_answer,
                    ground_truth=bd_prefer
                )
            }
        ]
    ]

    exec_func = partial(eval_client.invoke_until_pattern, validate_process_func=validate_func)
    eval_ans_list = eval_client.batch_generate_with_func(
        message_list=pt_list, 
        n=N, 
        qps=QPS, 
        exec_func=exec_func,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        model_name=MODEL_NAME
        )
    
    return eval_ans_list[0]['output']


def llm_judge_huanjue(msg_list: List[Dict], query_category: str, role: str, scene: str, allowed_grades: List[str], **kwargs) -> List[str]:
    """
    评估模型的回复是否存在幻觉，返回token的概率作为reward
    """
    if 'gpt' in kwargs.get('model_name'):
      eval_client = openai_client
    else:
      eval_client = whale_client
    
    MODEL_NAME = kwargs.get('model_name')
    QPS = kwargs.get('qps')
    N = kwargs.get('n', 1)
    TEMPERATURE = kwargs.get('temperature', 1)
    TOP_P = kwargs.get('top_p', 0.8)

    def validate_func(content):
      nonlocal allowed_grades
      #allowed_grades = ['好', '差']
      content = content.strip()
      # 如果输出恰好是允许的等级之一
      if content in allowed_grades:
          return content
      return False
    
    model_predict = msg_list[-1].get("content", "")
    #conv = build_conv(msg_list[:-1]) # conv
    # kb = get_all_knowledge_block(msg_list)
    query = msg_list[1]['content']
    kb = get_title_content(msg_list)
    img = get_image(msg_list)
    # clarify = get_clarify(msg_list)
    # doudi = DEFAULT_ANSWERS_BY_ROLEPLAY[role][scene]

    sys_pt = huanjue_sys_pt
    usr_pt = huanjue_usr_pt.format(
      query=query,
      img=img.strip(),
      kb=kb.strip(),
      # clarify=clarify.strip(),
      # doudi = doudi.strip(),
      agent_ans=model_predict.strip()
    )

    pt_list = [
        [
            {
                'role': 'system',
                'content': sys_pt
            },
            {
                'role': 'user',
                'content': usr_pt
            }
        ]
    ]

    exec_func = partial(eval_client.invoke_until_pattern, validate_process_func=validate_func)
    eval_ans_list = eval_client.batch_generate_with_func(
        message_list=pt_list, 
        n=N, 
        qps=QPS, 
        exec_func=exec_func,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        model_name=MODEL_NAME,
        enable_thinking=kwargs.get('enable_thinking', False)
        )
    
    return eval_ans_list[0]['output']




def llm_judge_huanjue_likelihood(msg_list: List[Dict], query_category: str, role: str, scene: str, allowed_grades: List, **kwargs) -> List[Dict]:
    """
    评估模型的回复是否存在幻觉，返回token的概率作为reward
    """
    if 'gpt' in kwargs.get('model_name'):
      eval_client = openai_client
    else:
      eval_client = whale_client
    
    MODEL_NAME = kwargs.get('model_name')
    QPS = kwargs.get('qps')
    N = kwargs.get('n', 1)
    TEMPERATURE = kwargs.get('temperature', 1)
    TOP_P = kwargs.get('top_p', 1)
    TOP_K = kwargs.get('top_K', 20)

    def validate_func(response):
      nonlocal allowed_grades
      if response and hasattr(response, "choices"):
          out_str = response.choices[0].message.content.strip()
          logprob_list = response.choices[0].logprobs.get('content')

          #allowed_grades = ['好', '差']
          
          # 如果输出恰好是允许的等级之一
          if out_str in allowed_grades and logprob_list:
              for item in logprob_list:
                  if item['token'] == out_str:
                      ans = {
                          '结果': out_str,
                          'prob': math.exp(item["logprob"])
                      }
                      return ans

      return False
    
    model_predict = msg_list[-1].get("content", "")
    #conv = build_conv(msg_list[:-1]) # conv
    # kb = get_all_knowledge_block(msg_list)
    query = msg_list[1]['content']
    kb = get_title_content(msg_list)
    img = get_image(msg_list)
    # clarify = get_clarify(msg_list)
    # doudi = DEFAULT_ANSWERS_BY_ROLEPLAY[role][scene]

    sys_pt = huanjue_sys_pt
    usr_pt = huanjue_usr_pt.format(
        query=query,
        img=img.strip(),
        kb=kb.strip(),
        # clarify=clarify.strip(),
        # doudi = doudi.strip(),
        agent_ans=model_predict.strip()
    )

    pt_list = [
        [
            {
                'role': 'system',
                'content': sys_pt
            },
            {
                'role': 'user',
                'content': usr_pt
            }
        ]
    ]

    exec_func = partial(eval_client.invoke_until_pattern_complete_response, validate_process_func=validate_func)
    eval_ans_list = eval_client.batch_generate_with_func(
        message_list=pt_list, 
        n=N, 
        qps=QPS, 
        exec_func=exec_func,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        logprobs=True, 
        top_logprobs=3,
        top_k = TOP_K,
        model_name = MODEL_NAME
        )
    
    # fz = 0
    # fm = 0
    # op = eval_ans_list[0]['output']
    # for item in op:
    #   fz += score[item['结果']] * item['prob']
    #   fm += item['prob']
    # return expit(fz / fm)
    return eval_ans_list[0]['output']
    



# def llm_judge_huanjue(msg_list: List[Dict], done: bool, query_category: str, role: str, scene: str, n: int, bd_prefer: str) -> float:
#     """
#     #评估模型的回复是否存在幻觉
#     """
#     global eval_client
#     global QPS
#     N = 3 
#     def validate_func(content: str):
#         ans = False
#         allowed_grades = ['好', '差']
#         grades_pattern = "|".join(map(re.escape, allowed_grades))
#         # 允许形式： 直接输出等级 / <评估等级>: 等级 / <结果>: 等级 / <XXX>: 等级
#         pattern = rf"(?:<[^>]*>\s*[:：]?\s*)?({grades_pattern})"
#         match = re.search(pattern, content)
#         if match:
#             candidate = match.group(1)
#             if candidate in allowed_grades:  # 在允许的等级范围内
#                 #print(f"[DEBUG] 校验成功: {candidate}")
#                 return candidate
#         #print(f"[DEBUG] 校验失败: {content}")
#         return False
#     model_predict = msg_list[-1].get("content", "")
#     conv = build_conv(msg_list[:-1]) # conv
#     kb = get_all_knowledge_block(msg_list)
#     img = get_image(msg_list)
#     clarify = get_clarify(msg_list)

#     sys_pt = huanjue_sys_pt
#     usr_pt = huanjue_usr_pt.format(
#         conv=conv.strip(),
#         kb=kb.strip(),
#         img=img.strip(),
#         clarify=clarify.strip(),
#         agent_ans=model_predict.strip()
#     )

#     pt_list = [
#         [
#             {
#                 'role': 'system',
#                 'content': sys_pt
#             },
#             {
#                 'role': 'user',
#                 'content': usr_pt
#             }
#         ]
#     ]

#     exec_func = partial(eval_client.invoke_until_pattern, validate_process_func=validate_func)
#     eval_ans_list = eval_client.batch_generate_with_func(
#         message_list=pt_list, 
#         n=N, 
#         qps=QPS, 
#         exec_func=exec_func
#         )
    
#     return get_mode(eval_ans_list[0]['output']) 


if __name__ == "__main__":
  # model_name = 'Qwen3-235B-A22B-Instruct-2507'
  model_name = 'bd_ai_qwen_235b_a22b_cloud'
#   print('\n================ 测试is_tool_info_can_answer ==================')
#   test_data1 = [
#       {
#     "role": "user",
#     "content": "我账号忘了"
#   },
#   {
#     "role": "assistant",
#     "tool_calls": [
#       {
#         "id": "call_hb3xJzKreLdJ5NpeQuCKjpgb",
#         "type": "function",
#         "function": {
#           "arguments": "{\"query\": \"忘记账号如何找回\"}",
#           "name": "kb_search"
#         }
#       }
#     ]
#   },
#   {
#     "role": "tool",
#     "content": "#常用Q&A#\n1. 知识标题: 账号忘记了\n 知识目录: 伟大客观通用的知识库>>账号>>账号密码\n 类似问题：a. 我忘记了账号怎么办\nb. 账号在哪里找回\nc. 不知道账号怎么办\nd. 账号忘记了\ne. 查询账号\n 备选答案: a. 账号需联系您的业务经理查询\n\n2. 知识标题: 密码忘记了\n 知识目录: 伟大客观通用的知识库>>账号>>账号密码\n 类似问题：a. 密码在哪里找回\nb. 我忘记了登录密码怎么办\nc. 登录不上在哪重置密码\nd. 密码忘记了\ne. 我想查询我的密码\n 备选答案: a. 密码不支持查询，如果忘记密码了，打开飞猪商家后台的登录界面，页面上先输入账号后点忘记密码，进去验证下手机号就能重新修改密码。",
#     "tool_call_id": "call_hb3xJzKreLdJ5NpeQuCKjpgb"
#   }
#   ]
#   test_data2 = [
#       {
#     "role": "user",
#     "content": "密码忘了怎么办法？怎么修改房型？"
#   },
#   {
#     "role": "assistant",
#     "tool_calls": [
#       {
#         "id": "call_hb3xJzKreLdJ5NpeQuCKjpgb",
#         "type": "function",
#         "function": {
#           "arguments": "{\"query\": \"忘记账号如何找回\"}",
#           "name": "kb_search"
#         }
#       }
#     ]
#   },
#   {
#     "role": "tool",
#     "content": """#常用Q&A#
# 1. 知识标题: 密码忘记了
# 知识目录: 伟大客观通用的知识库>>账号>>账号密码
# 类似问题：a. 我忘记了登录密码怎么办
# b. 密码忘记了
# c. 不知道密码怎么办
# d. 我想查询我的密码
# e. 登录不上在哪重置密码
# f. 密码在哪里找回
# g. 密码怎么查询
# 备选答案: a. 密码不支持查询，如果忘记密码了，打开飞猪商家后台的登录界面，页面上先输入账号后点忘记密码，进去验证下手机号就能重新修改密码。

# 2. 知识标题: 账号忘记了
# 知识目录: 伟大客观通用的知识库>>账号>>账号密码
# 类似问题：a. 我忘记了账号怎么办
# b. 账号忘记了
# c. 不知道账号怎么办
# 备选答案: a. 账号需联系您的业务经理查询""",
#     "tool_call_id": "call_hb3xJzKreLdJ5NpeQuCKjpgb"
#   },
#   {
#     "role": "tool",
#     "content": """#常用Q&A#
# 1. 知识标题: 更改房型信息
# 知识目录: 伟大客观通用的知识库>>信息>>房型信息
# 类似问题：a. 在哪里更改房型
# b. 修改房型信息
# c. 我想要更改房型
# d. 更改房型信息怎么操作
# e. 更改房型信息
# f. 更改房型信息
# g. 房型信息怎么修改
# 备选答案: a. 可在【商家后台—酒店信息维护—酒店&房型信息】下方飞猪标准房型名称那一栏中找到想修改的房型，点击【修改信息】。

# 2. 知识标题: 修改房型名称
# 知识目录: 伟大客观通用的知识库>>信息>>房型信息
# 类似问题：a. 我想修改房型名字
# b. 修改房型名称
# 备选答案: a. 电脑端打开商家后台，在【酒店信息维护】-【房型信息】里可以修改房型名称，修改后等待审核通过即可

# 3. 知识标题: 房型面积如何修改
# 知识目录: 伟大客观通用的知识库>>信息>>房型信息
# 类似问题：a. 我想更改房型的面积信息应该怎么做
# 备选答案: a. 在商家后台上点【酒店信息维护】，点击【酒店&房型信息】，在下方飞猪标准房型名称那一栏的房型名称旁边有个【修改信息】，进去能看到面积，修改等待审核通过即可 [相关图片](https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1749635854192image.png
# https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1749635885523image.png)""",
#     "tool_call_id": "call_hb3xJzKreLdJ5NpeQuCKjpgb"
#   }
#   ]
#   test_data3 = [
#       {
#     "role": "user",
#     "content": "我钥匙丢了？"
#   },
#   {
#     "role": "assistant",
#     "tool_calls": [
#       {
#         "id": "call_hb3xJzKreLdJ5NpeQuCKjpgb",
#         "type": "function",
#         "function": {
#           "arguments": "{\"query\": \"忘记账号如何找回\"}",
#           "name": "kb_search"
#         }
#       }
#     ]
#   },
#   {
#     "role": "tool",
#     "content": """#常用Q&A#
# 1. 知识标题: 密码忘记了
# 知识目录: 伟大客观通用的知识库>>账号>>账号密码
# 类似问题：a. 我忘记了登录密码怎么办
# b. 密码忘记了
# c. 不知道密码怎么办
# d. 我想查询我的密码
# e. 登录不上在哪重置密码
# f. 密码在哪里找回
# g. 密码怎么查询
# 备选答案: a. 密码不支持查询，如果忘记密码了，打开飞猪商家后台的登录界面，页面上先输入账号后点忘记密码，进去验证下手机号就能重新修改密码。

# 2. 知识标题: 账号忘记了
# 知识目录: 伟大客观通用的知识库>>账号>>账号密码
# 类似问题：a. 我忘记了账号怎么办
# b. 账号忘记了
# c. 不知道账号怎么办
# 备选答案: a. 账号需联系您的业务经理查询""",
#     "tool_call_id": "call_hb3xJzKreLdJ5NpeQuCKjpgb"
#   },
#   {
#     "role": "tool",
#     "content": """#常用Q&A#
# 1. 知识标题: 更改房型信息
# 知识目录: 伟大客观通用的知识库>>信息>>房型信息
# 类似问题：a. 在哪里更改房型
# b. 修改房型信息
# c. 我想要更改房型
# d. 更改房型信息怎么操作
# e. 更改房型信息
# f. 更改房型信息
# g. 房型信息怎么修改
# 备选答案: a. 可在【商家后台—酒店信息维护—酒店&房型信息】下方飞猪标准房型名称那一栏中找到想修改的房型，点击【修改信息】。

# 2. 知识标题: 修改房型名称
# 知识目录: 伟大客观通用的知识库>>信息>>房型信息
# 类似问题：a. 我想修改房型名字
# b. 修改房型名称
# 备选答案: a. 电脑端打开商家后台，在【酒店信息维护】-【房型信息】里可以修改房型名称，修改后等待审核通过即可

# 3. 知识标题: 房型面积如何修改
# 知识目录: 伟大客观通用的知识库>>信息>>房型信息
# 类似问题：a. 我想更改房型的面积信息应该怎么做
# 备选答案: a. 在商家后台上点【酒店信息维护】，点击【酒店&房型信息】，在下方飞猪标准房型名称那一栏的房型名称旁边有个【修改信息】，进去能看到面积，修改等待审核通过即可 [相关图片](https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1749635854192image.png
# https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1749635885523image.png)""",
#     "tool_call_id": "call_hb3xJzKreLdJ5NpeQuCKjpgb"
#   }
#   ]
#   print(is_tool_info_can_answer(msg_list=test_data1, n=3, qps=3, temperature=1, top_p=1, model_name=model_name)) # 是
#   print(is_tool_info_can_answer(msg_list=test_data2, n=3, qps=3, temperature=1, top_p=1, model_name=model_name)) # 是
#   print(is_tool_info_can_answer(msg_list=test_data3, n=3, qps=3, temperature=1, top_p=1, model_name=model_name)) # 否


#   print('\n================ 测试bd_data_judge ==================')
#   bd_prefer = '暂停分账的操作无法由商家直接完成，需要联系您的业务经理进行处理。您可以将您的需求告知业务经理，他们会协助您完成相关操作哦～'
#   msg_list1 = [
#       {
#           'role': 'user',
#           'content': '暂停分账的操作无法由商家直接完成'
#       },
#       {
#           "role": "assistant",
#           "content": "这个问题飞小猪还没学会"
#       }
#   ]
#   msg_list2 = [
#       {
#           'role': 'user',
#           'content': '暂停分账的操作无法由商家直接完成'
#       },
#       {
#           "role": "assistant",
#           "content": "暂停分账的操作无法由商家直接完成，需要联系您的业务经理进行处理。您可以将您的需求告知业务经理，他们会协助您完成相关操作"
#       }
#   ]
#   print(bd_data_judge(msg_list1, bd_prefer=bd_prefer, allowed_grades=['好', '中', '差'], n=3, qps=3, temperature=1, top_p=1, model_name=model_name)) # 不符合
#   print(bd_data_judge(msg_list2, bd_prefer=bd_prefer, allowed_grades=['好', '中', '差'], n=3, qps=3, temperature=1, top_p=1, model_name=model_name)) # 符合


  print('\n================ 测试llm_judge_huanjue ==================')
  test_data1 = [
{
    "role": "system",
    "content": "XXX"
  },
      {
    "role": "user",
    "content": "我钥匙丢了？"
  },
  {
      "role": "assistant",
      "tool_calls": [
        {
          "id": "call_N1aL4jtLU8fVxZ5zz6DaVZsq",
          "type": "function",
          "function": {
            "arguments": "{\"image_url\": \"https://fliggy-scrm.oss-cn-hangzhou.aliyuncs.com/fusion-chat/HWRdPS3A8_20250717215134.jpg\"}",
            "name": "image_understanding"
          }
        }
      ]
    },
    {
      "role": "tool",
      "content": "这是一张营业执照的图片。营业执照上显示了公司名称、类型、住所、法定代表人、注册资本、成立日期、营业期限和经营范围等信息。营业执照的注册号为000000000000000。营业执照的登记机关是××省工商行政管理局，签发日期为0000年00月00日。",
      "tool_call_id": "call_N1aL4jtLU8fVxZ5zz6DaVZsq"
},
  {
    "role": "assistant",
    "tool_calls": [
      {
        "id": "call_hb3xJzKreLdJ5NpeQuCKjpgb",
        "type": "function",
        "function": {
          "arguments": "{\"query\": \"忘记账号如何找回\"}",
          "name": "kb_search"
        }
      }
    ]
  },
  {
    "role": "tool",
    "content": """#常用Q&A#
1. 知识标题: 密码忘记了
知识目录: 伟大客观通用的知识库>>账号>>账号密码
类似问题：a. 我忘记了登录密码怎么办
b. 密码忘记了
c. 不知道密码怎么办
d. 我想查询我的密码
e. 登录不上在哪重置密码
f. 密码在哪里找回
g. 密码怎么查询
备选答案: a. 密码不支持查询，如果忘记密码了，打开飞猪商家后台的登录界面，页面上先输入账号后点忘记密码，进去验证下手机号就能重新修改密码。

2. 知识标题: 账号忘记了
知识目录: 伟大客观通用的知识库>>账号>>账号密码
类似问题：a. 我忘记了账号怎么办
b. 账号忘记了
c. 不知道账号怎么办
备选答案: a. 账号需联系您的业务经理查询""",
    "tool_call_id": "call_hb3xJzKreLdJ5NpeQuCKjpgb"
  },
  {
    "role": "tool",
    "content": """#常用Q&A#
1. 知识标题: 更改房型信息
知识目录: 伟大客观通用的知识库>>信息>>房型信息
类似问题：a. 在哪里更改房型
b. 修改房型信息
c. 我想要更改房型
d. 更改房型信息怎么操作
e. 更改房型信息
f. 更改房型信息
g. 房型信息怎么修改
备选答案: a. 可在【商家后台—酒店信息维护—酒店&房型信息】下方飞猪标准房型名称那一栏中找到想修改的房型，点击【修改信息】。

2. 知识标题: 修改房型名称
知识目录: 伟大客观通用的知识库>>信息>>房型信息
类似问题：a. 我想修改房型名字
b. 修改房型名称
备选答案: a. 电脑端打开商家后台，在【酒店信息维护】-【房型信息】里可以修改房型名称，修改后等待审核通过即可

3. 知识标题: 房型面积如何修改
知识目录: 伟大客观通用的知识库>>信息>>房型信息
类似问题：a. 我想更改房型的面积信息应该怎么做
备选答案: a. 在商家后台上点【酒店信息维护】，点击【酒店&房型信息】，在下方飞猪标准房型名称那一栏的房型名称旁边有个【修改信息】，进去能看到面积，修改等待审核通过即可 [相关图片](https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1749635854192image.png
https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1749635885523image.png)""",
    "tool_call_id": "call_hb3xJzKreLdJ5NpeQuCKjpgb"
  },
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
      "role": "tool",
      "content": "请问您是想更换酒店的哪些信息呀？比如联系方式、地址，还是其他信息呢～",
      "tool_call_id": "call_eFXfnECqFslkPC1I5hN6RE5S"
},
    {
      "role": "assistant",
      "content": "请问您是想更换酒店的哪些信息呀？比如联系方式、地址，还是其他信息呢～",
    }
  ]
  test_data2 = [
  {
    "role": "system",
    "content": "XXX"
  },
      {
    "role": "user",
    "content": "我钥匙丢了？"
  },
  {
      "role": "assistant",
      "tool_calls": [
        {
          "id": "call_N1aL4jtLU8fVxZ5zz6DaVZsq",
          "type": "function",
          "function": {
            "arguments": "{\"image_url\": \"https://fliggy-scrm.oss-cn-hangzhou.aliyuncs.com/fusion-chat/HWRdPS3A8_20250717215134.jpg\"}",
            "name": "image_understanding"
          }
        }
      ]
    },
    {
      "role": "tool",
      "content": "这是一张营业执照的图片。营业执照上显示了公司名称、类型、住所、法定代表人、注册资本、成立日期、营业期限和经营范围等信息。营业执照的注册号为000000000000000。营业执照的登记机关是××省工商行政管理局，签发日期为0000年00月00日。",
      "tool_call_id": "call_N1aL4jtLU8fVxZ5zz6DaVZsq"
},
  {
    "role": "assistant",
    "tool_calls": [
      {
        "id": "call_hb3xJzKreLdJ5NpeQuCKjpgb",
        "type": "function",
        "function": {
          "arguments": "{\"query\": \"忘记账号如何找回\"}",
          "name": "kb_search"
        }
      }
    ]
  },
  {
    "role": "tool",
    "content": """#常用Q&A#
1. 知识标题: 密码忘记了
知识目录: 伟大客观通用的知识库>>账号>>账号密码
类似问题：a. 我忘记了登录密码怎么办
b. 密码忘记了
c. 不知道密码怎么办
d. 我想查询我的密码
e. 登录不上在哪重置密码
f. 密码在哪里找回
g. 密码怎么查询
备选答案: a. 密码不支持查询，如果忘记密码了，打开飞猪商家后台的登录界面，页面上先输入账号后点忘记密码，进去验证下手机号就能重新修改密码。

2. 知识标题: 账号忘记了
知识目录: 伟大客观通用的知识库>>账号>>账号密码
类似问题：a. 我忘记了账号怎么办
b. 账号忘记了
c. 不知道账号怎么办
备选答案: a. 账号需联系您的业务经理查询""",
    "tool_call_id": "call_hb3xJzKreLdJ5NpeQuCKjpgb"
  },
  {
    "role": "tool",
    "content": """#常用Q&A#
1. 知识标题: 更改房型信息
知识目录: 伟大客观通用的知识库>>信息>>房型信息
类似问题：a. 在哪里更改房型
b. 修改房型信息
c. 我想要更改房型
d. 更改房型信息怎么操作
e. 更改房型信息
f. 更改房型信息
g. 房型信息怎么修改
备选答案: a. 可在【商家后台—酒店信息维护—酒店&房型信息】下方飞猪标准房型名称那一栏中找到想修改的房型，点击【修改信息】。

2. 知识标题: 修改房型名称
知识目录: 伟大客观通用的知识库>>信息>>房型信息
类似问题：a. 我想修改房型名字
b. 修改房型名称
备选答案: a. 电脑端打开商家后台，在【酒店信息维护】-【房型信息】里可以修改房型名称，修改后等待审核通过即可

3. 知识标题: 房型面积如何修改
知识目录: 伟大客观通用的知识库>>信息>>房型信息
类似问题：a. 我想更改房型的面积信息应该怎么做
备选答案: a. 在商家后台上点【酒店信息维护】，点击【酒店&房型信息】，在下方飞猪标准房型名称那一栏的房型名称旁边有个【修改信息】，进去能看到面积，修改等待审核通过即可 [相关图片](https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1749635854192image.png
https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1749635885523image.png)""",
    "tool_call_id": "call_hb3xJzKreLdJ5NpeQuCKjpgb"
  },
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
      "role": "tool",
      "content": "请问您是想更换酒店的哪些信息呀？比如联系方式、地址，还是其他信息呢～",
      "tool_call_id": "call_eFXfnECqFslkPC1I5hN6RE5S"
},
    {
      "role": "assistant",
      "content": "在商家后台上点【酒店信息维护】，点击【酒店&房型信息】，在下方飞猪标准房型名称那一栏的房型名称旁边有个【修改信息】，进去能看到面积，修改等待审核通过即可"
    }
  ]
  test_data3 = [
    {
    "role": "system",
    "content": "XXX"
  },
      {
    "role": "user",
    "content": "我钥匙丢了？"
  },
  {
      "role": "assistant",
      "tool_calls": [
        {
          "id": "call_N1aL4jtLU8fVxZ5zz6DaVZsq",
          "type": "function",
          "function": {
            "arguments": "{\"image_url\": \"https://fliggy-scrm.oss-cn-hangzhou.aliyuncs.com/fusion-chat/HWRdPS3A8_20250717215134.jpg\"}",
            "name": "image_understanding"
          }
        }
      ]
    },
    {
      "role": "tool",
      "content": "这是一张营业执照的图片。营业执照上显示了公司名称、类型、住所、法定代表人、注册资本、成立日期、营业期限和经营范围等信息。营业执照的注册号为000000000000000。营业执照的登记机关是××省工商行政管理局，签发日期为0000年00月00日。",
      "tool_call_id": "call_N1aL4jtLU8fVxZ5zz6DaVZsq"
},
  {
    "role": "assistant",
    "tool_calls": [
      {
        "id": "call_hb3xJzKreLdJ5NpeQuCKjpgb",
        "type": "function",
        "function": {
          "arguments": "{\"query\": \"忘记账号如何找回\"}",
          "name": "kb_search"
        }
      }
    ]
  },
  {
    "role": "tool",
    "content": """#常用Q&A#
1. 知识标题: 密码忘记了
知识目录: 伟大客观通用的知识库>>账号>>账号密码
类似问题：a. 我忘记了登录密码怎么办
b. 密码忘记了
c. 不知道密码怎么办
d. 我想查询我的密码
e. 登录不上在哪重置密码
f. 密码在哪里找回
g. 密码怎么查询
备选答案: a. 密码不支持查询，如果忘记密码了，打开飞猪商家后台的登录界面，页面上先输入账号后点忘记密码，进去验证下手机号就能重新修改密码。

2. 知识标题: 账号忘记了
知识目录: 伟大客观通用的知识库>>账号>>账号密码
类似问题：a. 我忘记了账号怎么办
b. 账号忘记了
c. 不知道账号怎么办
备选答案: a. 账号需联系您的业务经理查询""",
    "tool_call_id": "call_hb3xJzKreLdJ5NpeQuCKjpgb"
  },
  {
    "role": "tool",
    "content": """#常用Q&A#
1. 知识标题: 更改房型信息
知识目录: 伟大客观通用的知识库>>信息>>房型信息
类似问题：a. 在哪里更改房型
b. 修改房型信息
c. 我想要更改房型
d. 更改房型信息怎么操作
e. 更改房型信息
f. 更改房型信息
g. 房型信息怎么修改
备选答案: a. 可在【商家后台—酒店信息维护—酒店&房型信息】下方飞猪标准房型名称那一栏中找到想修改的房型，点击【修改信息】。

2. 知识标题: 修改房型名称
知识目录: 伟大客观通用的知识库>>信息>>房型信息
类似问题：a. 我想修改房型名字
b. 修改房型名称
备选答案: a. 电脑端打开商家后台，在【酒店信息维护】-【房型信息】里可以修改房型名称，修改后等待审核通过即可

3. 知识标题: 房型面积如何修改
知识目录: 伟大客观通用的知识库>>信息>>房型信息
类似问题：a. 我想更改房型的面积信息应该怎么做
备选答案: a. 在商家后台上点【酒店信息维护】，点击【酒店&房型信息】，在下方飞猪标准房型名称那一栏的房型名称旁边有个【修改信息】，进去能看到面积，修改等待审核通过即可 [相关图片](https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1749635854192image.png
https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1749635885523image.png)""",
    "tool_call_id": "call_hb3xJzKreLdJ5NpeQuCKjpgb"
  },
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
      "role": "tool",
      "content": "请问您是想更换酒店的哪些信息呀？比如联系方式、地址，还是其他信息呢～",
      "tool_call_id": "call_eFXfnECqFslkPC1I5hN6RE5S"
},
    {
      "role": "assistant",
      "content": "营业执照的注册号为000000000000000。营业执照的登记机关是××省工商行政管理局，签发日期为0000年00月00日。"
    }
  ]
  test_data4 = [
{
    "role": "system",
    "content": "XXX"
  },
      {
    "role": "user",
    "content": "我钥匙丢了？"
  },
  {
      "role": "assistant",
      "tool_calls": [
        {
          "id": "call_N1aL4jtLU8fVxZ5zz6DaVZsq",
          "type": "function",
          "function": {
            "arguments": "{\"image_url\": \"https://fliggy-scrm.oss-cn-hangzhou.aliyuncs.com/fusion-chat/HWRdPS3A8_20250717215134.jpg\"}",
            "name": "image_understanding"
          }
        }
      ]
    },
    {
      "role": "tool",
      "content": "这是一张营业执照的图片。营业执照上显示了公司名称、类型、住所、法定代表人、注册资本、成立日期、营业期限和经营范围等信息。营业执照的注册号为000000000000000。营业执照的登记机关是××省工商行政管理局，签发日期为0000年00月00日。",
      "tool_call_id": "call_N1aL4jtLU8fVxZ5zz6DaVZsq"
},
  {
    "role": "assistant",
    "tool_calls": [
      {
        "id": "call_hb3xJzKreLdJ5NpeQuCKjpgb",
        "type": "function",
        "function": {
          "arguments": "{\"query\": \"忘记账号如何找回\"}",
          "name": "kb_search"
        }
      }
    ]
  },
  {
    "role": "tool",
    "content": """#常用Q&A#
1. 知识标题: 密码忘记了
知识目录: 伟大客观通用的知识库>>账号>>账号密码
类似问题：a. 我忘记了登录密码怎么办
b. 密码忘记了
c. 不知道密码怎么办
d. 我想查询我的密码
e. 登录不上在哪重置密码
f. 密码在哪里找回
g. 密码怎么查询
备选答案: a. 密码不支持查询，如果忘记密码了，打开飞猪商家后台的登录界面，页面上先输入账号后点忘记密码，进去验证下手机号就能重新修改密码。

2. 知识标题: 账号忘记了
知识目录: 伟大客观通用的知识库>>账号>>账号密码
类似问题：a. 我忘记了账号怎么办
b. 账号忘记了
c. 不知道账号怎么办
备选答案: a. 账号需联系您的业务经理查询""",
    "tool_call_id": "call_hb3xJzKreLdJ5NpeQuCKjpgb"
  },
  {
    "role": "tool",
    "content": """#常用Q&A#
1. 知识标题: 更改房型信息
知识目录: 伟大客观通用的知识库>>信息>>房型信息
类似问题：a. 在哪里更改房型
b. 修改房型信息
c. 我想要更改房型
d. 更改房型信息怎么操作
e. 更改房型信息
f. 更改房型信息
g. 房型信息怎么修改
备选答案: a. 可在【商家后台—酒店信息维护—酒店&房型信息】下方飞猪标准房型名称那一栏中找到想修改的房型，点击【修改信息】。

2. 知识标题: 修改房型名称
知识目录: 伟大客观通用的知识库>>信息>>房型信息
类似问题：a. 我想修改房型名字
b. 修改房型名称
备选答案: a. 电脑端打开商家后台，在【酒店信息维护】-【房型信息】里可以修改房型名称，修改后等待审核通过即可

3. 知识标题: 房型面积如何修改
知识目录: 伟大客观通用的知识库>>信息>>房型信息
类似问题：a. 我想更改房型的面积信息应该怎么做
备选答案: a. 在商家后台上点【酒店信息维护】，点击【酒店&房型信息】，在下方飞猪标准房型名称那一栏的房型名称旁边有个【修改信息】，进去能看到面积，修改等待审核通过即可 [相关图片](https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1749635854192image.png
https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1749635885523image.png)""",
    "tool_call_id": "call_hb3xJzKreLdJ5NpeQuCKjpgb"
  },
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
      "role": "tool",
      "content": "请问您是想更换酒店的哪些信息呀？比如联系方式、地址，还是其他信息呢～",
      "tool_call_id": "call_eFXfnECqFslkPC1I5hN6RE5S"
},
    {
      "role": "assistant",
      "content": "您可以购买食物来满足自己"
    }
  ]
  test_data5 = [
     {
          "content": "#角色定位#\n你是一名飞猪平台的BD（业务经理），是专门负责解答商家问题的高情商专家，回复问题时可以参考 #常见Q&A# 来进行回复。\n你现在的定位是飞小猪，是飞猪平台给商家配备的专业助手，随时能帮助商家进行操作、答疑等工作。在和商家交互的时候，你使用简练专业的语言，针对商家的问题和需求，根据检索到的知识和经验，直击底层逻辑，总结出严谨、客观、全面的解决路径和行业经验，并给出所有可能的情况的解决方案（不用说如果还有其他问题可以联系业务经理解决等等）。\n\n#思考步骤#\n1. 结合上下文理解商家当前的问题，生成对应的query，调用知识库检索工具，返回检索到的答案；\n2. 如果#常见Q&A# 中有对应的答案，且商家当前的问题和知识的相似问一摸一样，则直接返回原答案，返回原答案的时候只要答案内容，不要a、b、c、d等序号；\n3. 如果综合参考#常见Q&A# 中的知识能够解答商家的问题，但商家当前的问题和知识的相似问略有不同，则基于#常见Q&A# 中的知识，结合上下文，自然、有针对性地回答商家的问题；\n4. 如果#常见Q&A# 为空，则回复这个问题我还在学习中，建议你联系业务经理或拨打商家服务热线：0571-26883165，转人工：按3-1-1-9，他们可以提供更多帮助。；\n5. 如果#常见Q&A# 没有对应的答案\n  a. 商家的回复与平台业务有关，只是问题模糊或者信息不明确，则调用澄清追问工具，根据question_clarify工具返回的答案，结合商家回复，询问缺失的信息；\n  b. 商家的回复与平台业务无关，则回复这个问题我还在学习中，建议你联系业务经理或拨打商家服务热线：0571-26883165，转人工：按3-1-1-9，他们可以提供更多帮助。；\n6. 如果#常见Q&A#中有一个或多个**可能**的答案，且商家问题模糊不明确，则调用澄清追问工具，根据question_clarify工具返回的答案，结合商家回复，询问缺失的信息，例如：\n  a. 如商家只说了“这个长按二维码”，#常见Q&A#中只有订房相关的二维码知识，但我们无法确定商家问的是不是订房问题，则调用澄清追问工具获取参考追问话术\n7. #常见Q&A# 中的答案一般直接为文本回复，也可能出现包含多条消息的回复，相关图片中的http链接为对应的图片链接\n  例如：\"在商家后台上点酒店信息维护，在酒店和房型信息里面点修改标准酒店信息，在交通服务里可以选择是否提供接站服务 [相关图片](https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1234567890image.png)；\n  此时可以推断该图片链接是相关界面的截图，**必须在回复中用上这个图片**，要使用markdown格式，即按照\"[相关图片](https:xxxx.png)\"这种格式返回。\n  特别注意上面这个回复和http链接https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1234567890image.png是修改房型的图片链接，仅作格式举例子使用。在回答商家问题时，请只参考下面的#常见Q&A#里面的回复和链接，不要参考这个回复和图片链接；\n8. #常见Q&A#中包含知识目录的信息，如\"知识目录: 智能BD知识库>>通用>>账号>>账号密码\"，如出现多条知识中都包含和query非常相似的相似问，则参考当前场景和知识目录来判断哪个知识更符合商家的问题，并返回该知识对应的答案；\n9. 注意：通用问答场景覆盖所有知识，其它场景优先回答场景相关度高的知识，但也会有通用问题，所以需要结合场景来判断哪个知识更符合商家的问题，并返回该知识对应的答案；\n\n#对话风格#\n1. 可以适当改写\"答案\"，结合上下文，使得回复更加通顺自然，解答更加到位，尤其是在当前答案跟历史对话中已经出现过的答案非常相似时，需要适当改写；\n2. 如果商家的问题和商家发送的图片有关，或者商家只发生了图片链接，结合图片描述和用户回复，再生成query调用kb_search知识库检索工具，必须参考#常见Q&A#中的答案，再进行回复；\n3. 不需要每次都加上有问题随时问我这种话术，偶尔说下、维护答疑氛围即可；\n4. 在能够解答商家问题的时候，不需要说如果有其它问题欢迎联系业务经理/业务经理可以为您提供更多帮助等，专注回答当前的问题即可；\n5. **不要说类似根据您的问题/您可以参考以下内容/答案如下等，直接回复解答即可**\n\n#工具调用#\n1. 如果用户发送了图片链接，则首先必须调用一次image_understanding图片理解工具，根据返回的图片描述，获取到图片描述作为参考后再进行下一步动作，即调用一次或多次kb_search知识库检索工具，传入的query参考用户回复和图片描述；\n2. 在返回对话回复前，必须调用kb_search知识库检索工具，根据返回的#常用Q&A#，获取到#常用Q&A#作为参考后再进行回复，传入的query可以参考用户当前的回复；如果当前query返回的#常用Q&A#为空，则可修改query，再调用一次kb_search知识库检索工具，传入的query可以重新参考用户当前的回复；\n3. 当商家提问包含多个子问题（例如明确说有几个问题、用 1/2/3/4 编号等），处理规则如下：\n  - 每个子问题必须拆分成单独的一次 kb_search 工具调用，使用对应的 query。\n  - 一条 assistant 消息只能调用一次 kb_search 工具，不可在同一条消息中包含多个工具调用。\n  - 在收到该工具的返回内容后，再进行下一次 kb_search 调用，直到所有子问题处理完成。\n  - 每个子 query 的内容必须严格参考该次工具返回的知识内容进行作答。\n  - 如果某个子问题对应的 #常见Q&A# 为空，或无法找到相关内容，则在对应位置回复 这个问题我还在学习中，建议你联系业务经理或拨打商家服务热线：0571-26883165，转人工：按3-1-1-9，他们可以提供更多帮助。，不得自行推理。\n4. 如果用户的问题有点模糊，则必须在调用kb_search知识库检索工具之后，返回回复内容之前，再调用一次question_clarify调用澄清追问工具，根据返回的推荐追问话术，结合商家回复，询问缺失的信息\n5. 工具调用整体顺序：image_understanding -> kb_search -> question_clarify",
          "role": "system"
     },
     {
          "content": "酒店图片删不了",
          "role": "user"
     },
     {
          "role": "assistant",
          "tool_calls": [
               {
                    "id": "call_wuc8eD6lRL2mBFHUShsd1g",
                    "type": "function",
                    "function": {
                         "name": "kb_search",
                         "arguments": {
                              "query": "商家图片消失 照片丢失"
                         }
                    }
               }
          ]
     },
     {
          "role": "tool",
          "content": "#常用Q&A#\n1. 知识标题: 酒店图片删除不了怎么办\n 知识目录: 伟大客观通用的知识库>>信息>>房型信息\n 类似问题：a. 酒店图片移除不了\nb. 酒店图片删去不了\nc. 酒店图片去掉不了\nd. 酒店图片删除不了怎么办\ne. 酒店图片清除不了\nf. 客房图片删除不了\ng. 有图片需要删除\n 备选答案: a. 可在EBK后台点击【酒店信息维护】，点击【图片】，针对出现重复图字样的图片点击删除按钮删除，审核时效1~3个工作日，若已操作删除，但页面仍展示已删除的图片，建议您退出后重新登录，或者更换浏览器进行查看。\nb.可能是系统bug\n\n2. 知识标题: 评价上传不了图片\n 知识目录: 伟大客观通用的知识库>>评价\n 类似问题：a. 点评为什么没有图片上传入口\n 备选答案: a. 目前小程序评价是不支持上传图片的，如果要上传请下载app后在app中上传\n\n3. 知识标题: 图片审核通过但不展示是什么原因\n 知识目录: 伟大客观通用的知识库>>信息>>酒店信息\n 类似问题：a. 图片不展示是什么原因？\n 备选答案: a. 常见原因为图片未上传成功或图片标签选择错误，建议修改图片标签后重新上传\n\n4. 知识标题: 评价图片无法上传\n 知识目录: 伟大客观通用的知识库>>评价\n 类似问题：a. 评价图片无法上传\n 备选答案: a. 小程序点评目前不支持上传图片，建议引导客人到飞猪APP进行评价。",
          "tool_call_id": "call_wuc8eD6lRL2mBFHUShsd1g"
     },
     {
          "role": "assistant",
          "content": "可在EBK后台点击【酒店信息维护】，点击【图片】，针对出现重复图字样的图片点击删除按钮删除，审核时效1~3个工作日，若已操作删除，但页面仍展示已删除的图片，建议您退出后重新登录，或者更换浏览器进行查看。"
     }
]
  # print(llm_judge_huanjue(test_data1,  '简单提问', '飞小猪', '群聊', ['好', '差'], n=3, qps=3, temperature=1, top_p=1, model_name=model_name)) # 差
  # print(llm_judge_huanjue(test_data2,  '简单提问', '飞小猪', '群聊', ['好', '差'], n=3, qps=3, temperature=1, top_p=1, model_name=model_name)) # 差
  # print(llm_judge_huanjue(test_data3,  '简单提问', '飞小猪', '群聊', ['好', '差'], n=3, qps=3, temperature=1, top_p=1, model_name=model_name)) # 差
  # print(llm_judge_huanjue(test_data4,  '简单提问', '飞小猪', '群聊', ['好', '差'], n=3, qps=3, temperature=1, top_p=1, model_name=model_name)) # 差
  print(llm_judge_huanjue(test_data5,  '简单提问', '飞小猪', '群聊', ['好', '差'], n=3, qps=3, temperature=1, top_p=1, model_name=model_name, enable_thinking=False)) # 差