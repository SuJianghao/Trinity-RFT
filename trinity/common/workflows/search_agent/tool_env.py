"""工具调用，封装为一个环境"""
# python -m trinity.common.workflows.search_agent.tool_env

import uuid
import time
import re
import asyncio
import string
from typing import Dict, Optional, Any, List, Tuple
from trinity.common.workflows.search_agent.tools.wiki_search import WikiSearchAsyncTool
from trinity.common.workflows.search_agent.utils import predict_preprocess, recursive_json_parse, gen_tool_call_id, get_latest_knowledge

def extract_solution(solution_str):
    """从响应中提取 <answer> 标签内容，如果无匹配或无文本则返回 None。"""
    answer_pattern = r'<answer>(.*?)</answer>'
    matches = list(re.finditer(answer_pattern, solution_str, re.DOTALL))
    
    if len(matches) == 0:
        return None
    
    # 最后一个匹配
    answer_text = matches[-1].group(1).strip()
    
    if answer_text == "":
        return None

    return answer_text




def normalize_answer(s):
    if not s:
        return ""
    def remove_articles(text): # 去除冠词
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text): # 
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def has_answer_tag(s: str) -> bool:
    # \s* 可选的空白字符，(.+?) 非贪婪匹配任意字符
    # pattern = r"<answer>.+?</answer>"
    # return re.search(pattern, s, flags=re.DOTALL) is not None
    if '<answer>' in s or '</answer>' in s:
        return True
    return False


def extract_tool_call_strings(text: str):
    # 找最后一个右括号
    end_index = text.rfind("}")
    if end_index == -1:
        return None

    # 倒序配对
    depth = 0
    start_index = None
    for i in range(end_index, -1, -1):  # 从end_index向前遍历
        if text[i] == '}':
            depth += 1
        elif text[i] == '{':
            depth -= 1
            if depth == 0:
                start_index = i
                break

    if start_index is None:
        return None

    return text[start_index:end_index+1]



class tool_node():
    tool_list = ['wiki_search']
    def __init__(self, logger=None):
        self.logger = logger
        self.wiki_search = WikiSearchAsyncTool()
        # self._closed = False  # 是否已经关闭
        
    
    async def step(self, memory: List[Dict], response_text: str, raw_tool_call_trajectory: list) -> Tuple[List[Dict], bool]: 
        if has_answer_tag(response_text): # 如果是答案,说明任务完成结束
            predict_answer = normalize_answer(extract_solution(response_text))
            if predict_answer: # 如果是合法的答案,任务完成，停止交互
                memory.append({"role": "assistant", "content": response_text})
                raw_tool_call_trajectory.append(response_text)
                stop_interact = True
                task_done = True
                return memory, stop_interact, task_done, raw_tool_call_trajectory
            else: # 如果不是合法的答案，任务未完成，停止交互
                memory.append({"role": "assistant", "content": response_text})
                raw_tool_call_trajectory.append(response_text)
                stop_interact = True
                task_done = False
                return memory, stop_interact, task_done, raw_tool_call_trajectory
        
        elif tool_node.is_tool_call(response_text): # 如果是工具调用
            response_json = tool_node.is_valid_tool_call(response_text)
            if response_json: # 如果是合法的工具调用
                # 进行调用
                memory = await self.tool_invoke(memory, response_text, response_json)
                stop_interact = False
                task_done = False
                raw_tool_call_trajectory.append(response_text)
                return memory, stop_interact, task_done, raw_tool_call_trajectory
            
            else: # 否则,更新memory，但是停止交互
                memory.append({"role": "assistant", "content": response_text})
                raw_tool_call_trajectory.append(response_text)
                stop_interact = True
                task_done = False
                return memory, stop_interact, task_done, raw_tool_call_trajectory

            
        else: # 如果既不是回答，也不是工具调用，那么更新memory，停止交互
            memory.append({"role": "assistant", "content": response_text})
            raw_tool_call_trajectory.append(response_text)
            stop_interact = True
            task_done = False
            return memory, stop_interact, task_done, raw_tool_call_trajectory
        
    @staticmethod
    def is_tool_call(response_text: str) -> bool:
        """判断是否是工具调用"""
        if (
            ('<tool_call>' in response_text) 
            or ('</tool_call>' in response_text) 
            # or any(tool in response_text for tool in tool_node.tool_list)
            or (('{' in response_text) and ('}' in response_text))
        ) or (
            isinstance(response_text, dict)
            and 'name' in response_text
        ):
            return True
        # elif (('<reasoning>' in response_text) or ('</reasoning>' in response_text)) and not has_answer_tag(response_text):
        #     return True 
        else:
            return False
        
    @staticmethod
    def is_valid_tool_call(response_text: str) -> bool:
        """
        判断是否是有效的工具调用
        1. 能够成功json解析
        2. name in tool_list
        3. arguments in tool_call 且 arguments的值是一个dict
        4. arguments的参数没有缺失
        """
        response_json = None
        if isinstance(response_text, str):
            extracted_tool_call = extract_tool_call_strings(response_text) # 提取出工具调用文本
            # print(extracted_tool_call)
            if extracted_tool_call:
                extracted_tool_call = predict_preprocess(extracted_tool_call)
                response_json = recursive_json_parse(extracted_tool_call) 
                # print(response_json)
            else:
                return False  
            # if '<tool_call>' in response_text and '</tool_call>' in response_text:
            #     matches = re.findall(r'<tool_call>(.*?)</tool_call>', response_text, re.S)
            #     if matches:
            #         if len(matches) >= 3: # 工具调用过于杂乱也算异常
            #             return False
            #         else:
            #             between = matches[-1].strip()  # 取最后一个匹配
            #             between = predict_preprocess(between) # 去除<tool_call>和<think>
            #             response_json = recursive_json_parse(between) # 递归地进行json解析
            #     # return response_json
            #     else:
            #         return False
            # else:
            #     return False
        elif isinstance(response_text, dict):
            response_json = response_text
        
        if not response_json:
            return False
        elif isinstance(response_json, dict) and 'name' in response_json and 'arguments' in response_json and isinstance(response_json['arguments'], dict) and response_json['name'] in tool_node.tool_list:
            if response_json['name'] == 'wiki_search' and 'query' in response_json['arguments']:
                return response_json
            # elif response_json['name'] == 'image_understanding' and 'image_url' in response_json['arguments']:
            #     return True
            # elif response_json['name'] == 'question_clarify' and response_json['arguments'] == {}:
            #     return True
            else:
                return False
        else:
            return False
        
    
    async def tool_invoke(self, memory: List[Dict], response_text: str, response_json: Dict) -> Dict:
        """
        调用工具
        输出：
        添加工具调用意图和工具返回结果的memory
        """
        # response_text = predict_preprocess(response_text) # 去除<tool_call>和<think>
        # response_json = recursive_json_parse(response_text) # 进行json解析

        
        # 调用相应工具
        if response_json['name'] == 'wiki_search':
            # tool_result = await self.wiki_search.query(query=response_json['arguments']['query'])
            tool_result = self.wiki_search.query(query=response_json['arguments']['query'])
        # elif response_json['name'] == 'image_understanding':
        #     tool_result = image_understanding(config, response_json['arguments']['image_url'])
        # elif response_json['name'] == 'question_clarify':
        #     knowledge_block = get_latest_knowledge(memory)
        #     tool_result = question_clarify(config, knowledge_block)
        
        # 拼装memory
        tool_call_id = gen_tool_call_id()
        tool_call_msg = {
            "role": "assistant",
            "content": response_text
        }
        # tool_call_msg = {
        #     "role": "assistant",
        #     "tool_calls": [
        #     {
        #         "id": tool_call_id,
        #         "type": "function",
        #         "function": response_json
        #     }
        #     ]
        # }
        tool_result_msg = {
            "role": "tool",
            "content": tool_result,
            "tool_call_id": tool_call_id
        }

        memory.append(tool_call_msg)
        memory.append(tool_result_msg)
        
        # 返回
        return memory


    # def close(self):
    #     """
    #     释放当前实例的资源。
    #     只是清理内容，不会立即销毁对象，销毁由 Python GC 自动完成。
    #     """
    #     if self._closed:
    #         return  # 已关闭就直接返回

    #     # 清理对象占用的大型数据属性
    #     for attr in list(self.__dict__.keys()):
    #         # 保留内部标记 _closed ，其他属性都清掉
    #         if attr not in ("_closed",):
    #             setattr(self, attr, None)

    #     self._closed = True


if __name__ == "__main__":
    env = tool_node()
    print('\n================ 测试recursive_json_parse ==================')
    response_text = "{\"name\": \"wiki_search\", \"arguments\": \"{\\\"query\\\": \\\"what is Python\\\"}\"}"
    print(recursive_json_parse(response_text))  

    response_text = "{\"name\": \"wiki_search\", \"arguments\": \"{\\\"query\\\": \\\"what is Python\\\"}\"}"
    print(recursive_json_parse(response_text))  


    print('\n================ 测试is_tool_call ==================')
    response_text = "<tool_call>\n{\"name\": \"wiki_search\", \"arguments\": \"{\\\"query\\\": \\\"what is Python\\\"}\"}\n</tool_call>"
    print(tool_node.is_tool_call(response_text))  # True

    response_text = "\n{\"name\": \"wiki_search\", \"arguments\": \"{\\\"query\\\": \\\"what is Python\\\"}\"}\n</tool_call>"
    print(tool_node.is_tool_call(response_text))  # True

    response_text = "<tool_call>\n{\"name\": \"wiki_search\", \"arguments\": \"{\\\"query\\\": \\\"what is Python\\\"}\"}\n"
    print(tool_node.is_tool_call(response_text))  # True

    response_text = "{\"name\": \"wiki_search\", \"arguments\": \"{\\\"query\\\": \\\"what is Python\\\"}\"}\n"
    print(tool_node.is_tool_call(response_text))  # True

    response_text = "<reasoning>Let's search for a guy who ate McDonalds everyday for a month. We can use a wiki_search to find relevant information.</reasoning>"
    print(tool_node.is_tool_call(response_text))  # False


    print('\n================ 测试is_valid_tool_call ==================')
    response_text = "<tool_call>\n{\"name\": \"wiki_search\", \"arguments\": \"{\\\"query\\\": \\\"what is Python\\\"}\"}\n</tool_call>"
    #print([response_text])
    print(tool_node.is_valid_tool_call(response_text)) # True

    response_text = "\n{\"name\": \"wiki_search\", \"arguments\": \"{\\\"query\\\": \\\"what is Python\\\"}\"}\n</tool_call>"
    print(tool_node.is_valid_tool_call(response_text)) # True

    response_text = "<tool_call>\n{\"name\": \"wiki_search\", \"arguments\": \"{\\\"query\\\": \\\"what is Python\\\"}\"}\n"
    print(tool_node.is_valid_tool_call(response_text)) # True

    response_text = "{\"name\": \"wiki_search\", \"arguments\": \"{\\\"query\\\": \\\"what is Python\\\"}\"}\n"
    print(tool_node.is_valid_tool_call(response_text)) # True

    response_text = "<reasoning>To identify who is being referred to in the song \"Auld Lang Syne,\" I will search Wikipedia for information on the song and its lyrics to find a direct mention of the subjects of the song.</reasoning>\n<tool_call>\n{\"name\": \"wiki_search\", \"arguments\": {\"query\": \"Auld Lang Syne song meaning\"}}\n"
    print(tool_node.is_valid_tool_call(response_text)) # True

    response_text = "<reasoning>To answer where Creon orders Antigone to be placed, I need to find information about Antigone from a reliable source like Wikipedia. I will use the wiki_search tool to get this information.</reasoning>\n<tool_call>\n{\"name\": \"wiki_search\", \"arguments\": {\"query\": \"Antigone from Oedipus Rex\"}}\n<tool_call>"
    print(tool_node.is_valid_tool_call(response_text)) # True


#     print('\n================ 测试wiki_search ==================')
#     # ---- 构造config ----
#     memory = [
#         {
#             'role': 'system',
#             'content': """#角色定位#
# 你是一名飞猪平台的BD（业务经理），是专门负责解答商家问题的高情商专家，回复问题时可以参考 #常见Q&A# 来进行回复。
# #思考步骤#
# 1. 结合上下文理解商家当前的问题，生成对应的query，调用知识库检索工具，返回检索到的答案；
# 2. 如果#常见Q&A# 中有对应的答案，且商家当前的问题和知识的相似问一摸一样，则直接返回原答案，返回原答案的时"""
#         },
#         {
#             'role': 'user',
#             'content': "密码忘了怎么办？"
#         },
#         {
#             'role': 'assistant',
#             'content': "密码忘了怎么办？"
#         }
#         ]
#     uid = "12345"
#     role = "飞小猪"
#     scene = "群聊"
#     current_messages, chat_history = memory[-1], memory[1:-1]
#     config = {
#         "configurable": {
#             "thread_id": f"QA_{role}_{scene}_{uid}_{time.time()}",
#             "request_id": 'request' + '_' + uid,
#             "unique_id": uid,
#             "trace_id": 'trace_id' + '_' + uid,
#             "current_message": current_messages,
#             "chat_history": chat_history,
#             "node_round": 1,
#             "hid": 460436001007,
#             "app_id": 'app_id' + '_' + uid,
#             "sys_trigger_call_info": '',
#             "agent_name": 'generalQA',
#             "roleplay_name": role,
#             "chat_scene": scene,
#             "catIds": [],
#             "fast": False,
#             "enable_thinking": False,
#         }
#     }
#     test_query = "密码忘了怎么办？"
#     result = kb_search(config, query=test_query)
#     print("测试返回结果:", result)


#     print('\n================ 测试question_clarify ==================')
#     # ---- 构造knowledge_block ----
#     knowledge_block = """常用Q&A#
# 1. 知识标题: 承诺函怎么填
# 知识目录: 伟大客观通用的知识库>>新签>>新签问题
# 类似问题：a. 账号承诺函
# b. 账号承诺函如何填
# c. 承诺函不会填
# d. 承诺函要怎么填
# e. 承诺函怎么填
# 备选答案: a. 承诺函文件打印出来，签法人名字，签日期，盖公章，如果没有公章，就把法人身份证放在空白处拍照即可 [相关图片](https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1756796435093账号承诺函.png)

# 2. 知识标题: 结算账户承诺函
# 知识目录: 伟大客观通用的知识库>>财务>>结算信息
# 类似问题：a. 结算账户承诺函
# b. 承诺函模板给我一份
# c. 承诺函我方是填什么
# 备选答案: a. 在商家后台修改结算账户时修改账户名称，下方就会跳出承诺函模板的下载入口，承诺函的第一行我方的位置，要填写营业执照名字或者法人名字。盖章请加盖入驻酒店主体公章或合同专用章或财务专用章

# 3. 知识标题: 怎么上传承诺函？
# 知识目录: 伟大客观通用的知识库>>新签>>入驻问题
# 类似问题：a. 怎么上传承诺函？
# b. 怎么上传承诺函？
# 备选答案: a. 需要用谷歌或者火狐浏览器登陆签约后台，然后按提示进行操作。"""
#     result = question_clarify(config, knowledge_block)
#     print("测试返回结果:", result)


#     print('\n================ 测试image_understanding ==================')
#     img_url = 'http://image-training-data.oss-cn-hangzhou.aliyuncs.com/quxian/qa-agent/mm_query_img/1757933480315_b6ed1e60d4f44b3c971b396cc9d3df4f.jpg?OSSAccessKeyId=LTAI5t94XktyxcaQVpWe8aBT&Expires=1776232840&Signature=2Z1au%2BJ26un2RNLXm0Mb%2B%2BdHACM%3D'
#     result = image_understanding(config, img_url)
#     print("测试返回结果:", result)


    print('\n================ 最终答复 ==================')
    memory = [
        {
            'role': 'user',
            'content': 'What serial killer, who buried the remains of 26 of his victims in his Chicago crawl space, was known as the “Killer Clown”?'
        },
        {
            'role': 'assistant',
            'content': '<think> To find out who was the serial killer known as the “Killer Clown,” we’ll use the wiki_search tool to gather information about this specific individual. </think>\n<tool_call>\n{\"name\": \"wiki_search\", \"arguments\": \"{\\\"query\\\": \\\"what is Python\\\"}\"}\n</tool_call>'
        }
    ]
    response_text = "<think>xxxx</think>\n<answer>xxxx</answer>"
    print(asyncio.run(env.step(memory, response_text, [])))


    print('\n================ 是工具调用但不合法 ==================')
    memory = [
        {
            'role': 'user',
            'content': 'What serial killer, who buried the remains of 26 of his victims in his Chicago crawl space, was known as the “Killer Clown”?'
        },
        {
            'role': 'assistant',
            'content': '<think> To find out who was the serial killer known as the “Killer Clown,” we’ll use the wiki_search tool to gather information about this specific individual. </think>\n<tool_call>\n{\"name\": \"wiki_search\", \"arguments\": \"{\\\"query\\\": \\\"what is Python\\\"}\"}\n</tool_call>'
        }
    ]
    response_text = "<reasoning>I need to find out who the song \"Auld Lang Syne\" is about. To do this, I will search Wikipedia for information on the song and see if it mentions the intended subject.</reasoning> \nimonial_search({\n    \"query\": \"Auld Lang Syne\"\n})"
    print(asyncio.run(env.step(memory=memory, response_text=response_text, raw_tool_call_trajectory=[]))) # False

    response_text = "<reasoning>\nFrom the search results, it is mentioned that Caucasus Leopards (Panthera pardus caucazica) have been found in Vashlovani National Park in southeastern Georgia. The search also mentions Tusheti National Park in north-eastern Georgia and describes it having a rich biodiversity including leopards. However, there is no explicit mention of a specific subspecies such as Asia Minor leopard in any of these parks. The Asia Minor leopard, or Panthera pardus taurica, is not specifically mentioned in the provided texts. We can infer that the park referred to in the context of leopards in Georgia is Vashlovani National Park, since the text directly mentions leopards in this park.\n</reasoning>\n<lemma_search query=\"Caucasus leopard in Vashlovani National Park\"></lemma_search>"
    print(asyncio.run(env.step(memory=memory, response_text=response_text, raw_tool_call_trajectory=[]))) # False


    print('\n================ 是工具调用且合法 ==================')
    memory = [
        {
            'role': 'user',
            'content': 'What serial killer, who buried the remains of 26 of his victims in his Chicago crawl space, was known as the “Killer Clown”?'
        },
        {
            'role': 'assistant',
            'content': '<think> To find out who was the serial killer known as the “Killer Clown,” we’ll use the wiki_search tool to gather information about this specific individual. </think>\n<tool_call>\n{\"name\": \"wiki_search\", \"arguments\": \"{\\\"query\\\": \\\"what is Python\\\"}\"}\n</tool_call>'
        }
    ]
    response_text = "<think>xxxx</think>\n<tool_call>\n{\"name\": \"wiki_search\", \"arguments\": \"{\\\"query\\\": \\\"what is Python\\\"}\"}\n</tool_call>"
    print(asyncio.run(env.step(memory=memory, response_text=response_text, raw_tool_call_trajectory=[]))) 


    print('\n================ 其他不合理的答案 ==================')
    memory = [
        {
            'role': 'user',
            'content': 'What serial killer, who buried the remains of 26 of his victims in his Chicago crawl space, was known as the “Killer Clown”?'
        },
        {
            'role': 'assistant',
            'content': '<think> To find out who was the serial killer known as the “Killer Clown,” we’ll use the wiki_search tool to gather information about this specific individual. </think>\n<tool_call>\n{\"name\": \"wiki_search\", \"arguments\": \"{\\\"query\\\": \\\"what is Python\\\"}\"}\n</tool_call>'
        }
    ] # 只有推理
    response_text = "<reasoning>Let's search for a guy who ate McDonalds everyday for a month. We can use a wiki_search to find relevant information.</reasoning>"
    print(asyncio.run(env.step(memory=memory, response_text=response_text, raw_tool_call_trajectory=[]))) 


    memory = [
        {
            'role': 'user',
            'content': 'What serial killer, who buried the remains of 26 of his victims in his Chicago crawl space, was known as the “Killer Clown”?'
        },
        {
            'role': 'assistant',
            'content': '<think> To find out who was the serial killer known as the “Killer Clown,” we’ll use the wiki_search tool to gather information about this specific individual. </think>\n<tool_call>\n{\"name\": \"wiki_search\", \"arguments\": \"{\\\"query\\\": \\\"what is Python\\\"}\"}\n</tool_call>'
        }
    ] # 复读机
    response_text = "brtc\nbrtc\nbrtc\nbrtc\nbrtc\nbrtc\nbrtc\nbrtc\nbrtc\nbrtc\nbrtc"
    print(asyncio.run(env.step(memory=memory, response_text=response_text, raw_tool_call_trajectory=[]))) 



    print('\n================ has_answer_tag ==================')
    print(has_answer_tag("hello <answer>123</answer> world"))  # True
    print(has_answer_tag("hello 123</answer> world"))  # True
    print(has_answer_tag("hello <answer>123 world"))  # True
    print(has_answer_tag("hello world"))  # False