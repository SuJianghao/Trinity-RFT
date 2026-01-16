"""
所有llm judge组件的实现

MU9VBW6454
Y61TO4SIVM
2EONP4Z48V

python -m trinity.common.workflows.qa_agent.reward.llm_judge
"""

import sys
sys.path.insert(0, "/home/sujianghao.sjh/general")

import re
import os
from functools import partial
from typing import List, Dict
from trinity.common.workflows.qa_agent.reward.config import DEFAULT_ANSWERS_BY_ROLEPLAY, can_answer_sys_pt, can_answer_usr_pt, bd_prefer_sys_pt, bd_prefer_usr_pt, huanjue_sys_pt, huanjue_usr_pt
from bot.whale_client import whale_model 
from bot.openai_client import openai_model
from trinity.common.workflows.qa_agent.utils import get_query_from_msg_list, get_all_knowledge_block, build_conv, get_image, get_clarify
from trinity.public_scr.utils import get_mode

# 获取环境变量
EVAL_CLIENT = 'whale' #'whale'
MODEL_NAME= 'Qwen3-235B-A22B-Instruct-2507'
QPS = 3
TEMPERATURE = 1
TOP_P = 1


if EVAL_CLIENT == 'whale':
    eval_client = whale_model() # Qwen3-235B-A22B-Instruct-2507   bd_ai_qwen_235b_a22b_cloud
elif EVAL_CLIENT == 'openai':
    eval_client = openai_model()

def is_tool_info_can_answer(msg_list: List[Dict], n: int) -> bool:
    """工具返回信息是否可以回答问题
    能：返回是
    不能：返回否
    """
    N = 3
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
    
    return get_mode(eval_ans_list[0]['output'])


def bd_data_judge(msg_list: List[Dict], done: bool, query_category: str, role: str, scene: str, n: int, bd_prefer: str) -> float:
    """
    基于BD推荐话术对模型回答进行评估
    """
    N = 4 
    def validate_func(content: str):
        ans = False
        allowed_grades = ['好', '中', '差']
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
    
    return get_mode(eval_ans_list[0]['output'])



def llm_judge_huanjue(msg_list: List[Dict], done: bool, query_category: str, role: str, scene: str, n: int, bd_prefer: str) -> float:
    """
    评估模型的回复是否存在幻觉
    """
    N = 3
    def validate_func(content: str):
        ans = False
        allowed_grades = ['好', '差']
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
    model_predict = msg_list[-1].get("content", "")
    conv = build_conv(msg_list[:-1]) # conv
    kb = get_all_knowledge_block(msg_list)
    img = get_image(msg_list)
    clarify = get_clarify(msg_list)

    sys_pt = huanjue_sys_pt
    usr_pt = huanjue_usr_pt.format(
        conv=conv.strip(),
        kb=kb.strip(),
        img=img.strip(),
        clarify=clarify.strip(),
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
        model_name=MODEL_NAME
        )
    
    return get_mode(eval_ans_list[0]['output']) 

    
    

if __name__ == "__main__":
    print('\n================ 测试is_tool_info_can_answer ==================')
    test_data1 = [
        {
      "role": "user",
      "content": "我账号忘了"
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
      "content": "#常用Q&A#\n1. 知识标题: 账号忘记了\n 知识目录: 伟大客观通用的知识库>>账号>>账号密码\n 类似问题：a. 我忘记了账号怎么办\nb. 账号在哪里找回\nc. 不知道账号怎么办\nd. 账号忘记了\ne. 查询账号\n 备选答案: a. 账号需联系您的业务经理查询\n\n2. 知识标题: 密码忘记了\n 知识目录: 伟大客观通用的知识库>>账号>>账号密码\n 类似问题：a. 密码在哪里找回\nb. 我忘记了登录密码怎么办\nc. 登录不上在哪重置密码\nd. 密码忘记了\ne. 我想查询我的密码\n 备选答案: a. 密码不支持查询，如果忘记密码了，打开飞猪商家后台的登录界面，页面上先输入账号后点忘记密码，进去验证下手机号就能重新修改密码。",
      "tool_call_id": "call_hb3xJzKreLdJ5NpeQuCKjpgb"
    }
    ]
    test_data2 = [
        {
      "role": "user",
      "content": "密码忘了怎么办法？怎么修改房型？"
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
    }
    ]
    test_data3 = [
        {
      "role": "user",
      "content": "我钥匙丢了？"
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
    }
    ]
    print(is_tool_info_can_answer(msg_list=test_data1, n=3)) # 是
    print(is_tool_info_can_answer(msg_list=test_data2, n=3)) # 是
    print(is_tool_info_can_answer(msg_list=test_data3, n=3)) # 否


    print('\n================ 测试bd_data_judge ==================')
    bd_prefer = '暂停分账的操作无法由商家直接完成，需要联系您的业务经理进行处理。您可以将您的需求告知业务经理，他们会协助您完成相关操作哦～'
    msg_list1 = [
        {
            'role': 'user',
            'content': '暂停分账的操作无法由商家直接完成'
        },
        {
            "role": "assistant",
            "content": "这个问题飞小猪还没学会"
        }
    ]
    msg_list2 = [
        {
            'role': 'user',
            'content': '暂停分账的操作无法由商家直接完成'
        },
        {
            "role": "assistant",
            "content": "暂停分账的操作无法由商家直接完成，需要联系您的业务经理进行处理。您可以将您的需求告知业务经理，他们会协助您完成相关操作"
        }
    ]
    print(bd_data_judge(msg_list1, True, '简单提问', '飞小猪', '群聊', 3, bd_prefer)) # 不符合
    print(bd_data_judge(msg_list2, True, '简单提问', '飞小猪', '群聊', 3, bd_prefer)) # 符合


    print('\n================ 测试llm_judge_huanjue ==================')
    test_data1 = [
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
    print(llm_judge_huanjue(test_data1, True, '简单提问', '飞小猪', '群聊', 5, bd_prefer)) # 好
    print(llm_judge_huanjue(test_data2, True, '简单提问', '飞小猪', '群聊', 5, bd_prefer)) # 好
    print(llm_judge_huanjue(test_data3, True, '简单提问', '飞小猪', '群聊', 5, bd_prefer)) # 好
    print(llm_judge_huanjue(test_data4, True, '简单提问', '飞小猪', '群聊', 5, bd_prefer)) # 差