"""工具调用，封装为一个环境"""
# python -m trinity.common.workflows.qa_agent.tool_env

import uuid
import time
import re
from typing import Dict, Optional, Any, List, Tuple
from trinity.common.workflows.qa_agent_v1.tools import kb_search, question_clarify, image_understanding
from trinity.common.workflows.qa_agent_v1.utils import predict_preprocess, recursive_json_parse, gen_tool_call_id, get_latest_knowledge


def normalize_answer(s: str):
    s = predict_preprocess(s)
    s = s.strip()
    if not s:
        return None
    return s


def split_memory(memory: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """
    从 memory 中提取当前对话和历史对话

    Args:
        memory: List[Dict] 对话列表，每个 Dict 包含至少 "role" 和 "content"

    Returns:
        current_messages: List[Dict]，最后一个 user 的消息
        chat_history: List[Dict]，从 system 到最后一个 user 之间的消息（不包括 system）
    """
    if not memory:
        return [], []

    # 找到最后一个 user 消息的位置
    last_user_idx = None
    for idx in range(len(memory)-1, -1, -1):
        if memory[idx].get("role") == "user":
            last_user_idx = idx
            break
    
    if last_user_idx is None:
        # 没有 user 消息
        return [], memory[1:]

    # 最后一个 user 消息
    current_messages = [memory[last_user_idx]]

    # 历史对话：去掉 system，自 system 后开始取，直到最后一个 user 之前
    chat_history = []
    for msg in memory[:last_user_idx]:
        if msg.get("role") != "system":
            chat_history.append(msg)

    return current_messages, chat_history



class tool_node():
    tool_list = ['kb_search', 'image_understanding', 'question_clarify']
    def __init__(self, role, scene, logger=None):
        self.role = role
        self.scene = scene
        self.logger = logger
        # self._closed = False  # 是否已经关闭
        

    async def step(self, memory: List[Dict], response_text: str, raw_tool_call_trajectory: list) -> Tuple[List[Dict], bool]: 
        if tool_node.is_tool_call(response_text): # 如果是工具调用
            response_json = tool_node.is_valid_tool_call(response_text)
            if response_json: # 如果是合法的工具调用
                # 进行调用
                memory = tool_node.tool_invoke(memory, response_text, response_json, self.role, self.scene)
                stop_interact = False
                task_done = False
                raw_tool_call_trajectory.append(response_text)
                return memory, stop_interact, task_done, raw_tool_call_trajectory
            
                # if cur_step < max_step - 1: 
                #     # 如果不是最后一个step
                #     done = False
                #     return memory, done, raw_tool_call_trajectory
                # else: 
                #     # 如果是最后一个step，则更新memory，避免空长度response样本
                #     done = False 
                #     response_text = re.sub(r'<think>\s*</think>\s*', '', response_text)
                #     memory.append({"role": "assistant", "content": response_text})
                #     raw_tool_call_trajectory.append(response_text)
                #     return memory, done, raw_tool_call_trajectory


        else: # 如果不是，则说明agent给出了最终答复
            predict_answer = normalize_answer(response_text)
            if predict_answer: # 如果是合法的答案,任务完成，停止交互
                memory.append({"role": "assistant", "content": response_text})
                # raw_tool_call_trajectory.append(response_text)
                stop_interact = True
                task_done = True
                return memory, stop_interact, task_done, raw_tool_call_trajectory

        # 其余所有情况
        memory.append({"role": "assistant", "content": response_text})
        # raw_tool_call_trajectory.append(response_text)
        stop_interact = True
        task_done = False
        return memory, stop_interact, task_done, raw_tool_call_trajectory


    @staticmethod
    def is_tool_call(response_text: str) -> bool:
        """判断是否是工具调用"""
        if (
            ('tool_call' in response_text) 
            or ('tool' in response_text) 
            or any(tool in response_text for tool in tool_node.tool_list)
            or ('{' in response_text)
            or ('}' in response_text)
        ) or (
            isinstance(response_text, dict)
            and 'name' in response_text
        ):
            return True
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
        if isinstance(response_text, str):
            response_text = predict_preprocess(response_text) # 去除<tool_call>和<think>
            response_json = recursive_json_parse(response_text) # 递归地进行json解析
        elif isinstance(response_text, dict):
            response_json = response_text
        if not response_json:
            return False
        elif isinstance(response_json, dict) and 'name' in response_json and 'arguments' in response_json and isinstance(response_json['arguments'], dict) and response_json['name'] in tool_node.tool_list:
            if response_json['name'] == 'kb_search' and 'query' in response_json['arguments']:
                return response_json
            elif response_json['name'] == 'image_understanding' and 'image_url' in response_json['arguments']:
                return response_json
            elif response_json['name'] == 'question_clarify' and response_json['arguments'] == {}:
                return response_json
            else:
                return False
        else:
            return False
        

    @staticmethod
    def tool_invoke(memory: List[Dict], response_text: str, response_json: Dict, role: str, scene: str) -> Dict:
        """
        调用工具
        输出：
        添加工具调用意图和工具返回结果的memory
        """
        # response_text = predict_preprocess(response_text) # 去除<tool_call>和<think>
        # response_json = recursive_json_parse(response_text) # 进行json解析
        
        # 拼装config
        current_messages, chat_history = split_memory(memory)
        uid = str(uuid.uuid4())
        config = {"configurable": {
        "thread_id": f"QA_{role}_{scene}_{uid}_{time.time()}", #TODO
                               'request_id': 'request' + '_' + uid,
                               'unique_id': uid,
                               'trace_id': 'trace_id' + '_' + uid,
                               'current_message': current_messages, 
                               'chat_history': chat_history,
                               'node_round': 1,
                               'hid': 460436001007,
                               'app_id': 'app_id' + '_' + uid,
                               'sys_trigger_call_info': '',
                               'agent_name': 'generalQA',
                               'roleplay_name': role,
                               'chat_scene': scene,
                               'catIds': [],
                               'fast': False,
                               'enable_thinking': False,
                               },
              }
        # 调用相应工具
        if response_json['name'] == 'kb_search':
            tool_result = kb_search(config, response_json['arguments']['query'])
        elif response_json['name'] == 'image_understanding':
            tool_result = image_understanding(config, response_json['arguments']['image_url'])
        elif response_json['name'] == 'question_clarify':
            knowledge_block = get_latest_knowledge(memory)
            tool_result = question_clarify(config, knowledge_block)
        
        # 拼装memory
        tool_call_id = gen_tool_call_id()
        tool_call_msg = {
            "role": "assistant",
            "tool_calls": [
            {
                "id": tool_call_id,
                "type": "function",
                "function": response_json
            }
            ]
        }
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
    print('\n================ 测试recursive_json_parse ==================')
    response_text = "{\"name\": \"kb_search\", \"arguments\": \"{\\\"query\\\": \\\"照片处理时间\\\"}\"}"
    print(recursive_json_parse(response_text))  

    print('\n================ 测试is_tool_call ==================')
    response_text = "{\"name\": \"kb_search\", \"arguments\": \"{\\\"query\\\": \\\"照片处理时间\\\"}\"}"
    print(tool_node.is_tool_call(response_text))  

    print('\n================ 测试is_valid_tool_call ==================')
    response_text = "{\"name\": \"kb_search\", \"arguments\": \"{\\\"query\\\": \\\"照片处理时间\\\"}\"}"
    print(tool_node.is_valid_tool_call(response_text)) 

    print('\n================ 测试kb_search ==================')
    # ---- 构造config ----
    memory = [
        {
            'role': 'system',
            'content': """#角色定位#
你是一名飞猪平台的BD（业务经理），是专门负责解答商家问题的高情商专家，回复问题时可以参考 #常见Q&A# 来进行回复。
#思考步骤#
1. 结合上下文理解商家当前的问题，生成对应的query，调用知识库检索工具，返回检索到的答案；
2. 如果#常见Q&A# 中有对应的答案，且商家当前的问题和知识的相似问一摸一样，则直接返回原答案，返回原答案的时"""
        },
        {
            'role': 'user',
            'content': "密码忘了怎么办？"
        },
        {
            'role': 'assistant',
            'content': "密码忘了怎么办？"
        }
        ]
    uid = "12345"
    role = "飞小猪"
    scene = "群聊"
    current_messages, chat_history = memory[-1], memory[1:-1]
    config = {
        "configurable": {
            "thread_id": f"QA_{role}_{scene}_{uid}_{time.time()}",
            "request_id": 'request' + '_' + uid,
            "unique_id": uid,
            "trace_id": 'trace_id' + '_' + uid,
            "current_message": current_messages,
            "chat_history": chat_history,
            "node_round": 1,
            "hid": 460436001007,
            "app_id": 'app_id' + '_' + uid,
            "sys_trigger_call_info": '',
            "agent_name": 'generalQA',
            "roleplay_name": role,
            "chat_scene": scene,
            "catIds": [],
            "fast": False,
            "enable_thinking": False,
        }
    }
    test_query = "密码忘了怎么办？"
    result = kb_search(config, query=test_query)
    print("测试返回结果:", result)


    print('\n================ 测试question_clarify ==================')
    # ---- 构造knowledge_block ----
    knowledge_block = """常用Q&A#
1. 知识标题: 承诺函怎么填
知识目录: 伟大客观通用的知识库>>新签>>新签问题
类似问题：a. 账号承诺函
b. 账号承诺函如何填
c. 承诺函不会填
d. 承诺函要怎么填
e. 承诺函怎么填
备选答案: a. 承诺函文件打印出来，签法人名字，签日期，盖公章，如果没有公章，就把法人身份证放在空白处拍照即可 [相关图片](https://fliggy-alime-kc.oss-cn-hangzhou.aliyuncs.com/kc/kc-import/Xbot-1756796435093账号承诺函.png)

2. 知识标题: 结算账户承诺函
知识目录: 伟大客观通用的知识库>>财务>>结算信息
类似问题：a. 结算账户承诺函
b. 承诺函模板给我一份
c. 承诺函我方是填什么
备选答案: a. 在商家后台修改结算账户时修改账户名称，下方就会跳出承诺函模板的下载入口，承诺函的第一行我方的位置，要填写营业执照名字或者法人名字。盖章请加盖入驻酒店主体公章或合同专用章或财务专用章

3. 知识标题: 怎么上传承诺函？
知识目录: 伟大客观通用的知识库>>新签>>入驻问题
类似问题：a. 怎么上传承诺函？
b. 怎么上传承诺函？
备选答案: a. 需要用谷歌或者火狐浏览器登陆签约后台，然后按提示进行操作。"""
    result = question_clarify(config, knowledge_block)
    print("测试返回结果:", result)


    print('\n================ 测试image_understanding ==================')
    img_url = 'http://image-training-data.oss-cn-hangzhou.aliyuncs.com/quxian/qa-agent/mm_query_img/1757933480315_b6ed1e60d4f44b3c971b396cc9d3df4f.jpg?OSSAccessKeyId=LTAI5t94XktyxcaQVpWe8aBT&Expires=1776232840&Signature=2Z1au%2BJ26un2RNLXm0Mb%2B%2BdHACM%3D'
    result = image_understanding(config, img_url)
    print("测试返回结果:", result)


    print('\n================ 测试tool_invoke ==================')
    memory = [{'content': '权益服务是啥，取消了为什么还有，可以不提供吗？', 'role': 'user'}, {'role': 'assistant', 'tool_calls': [{'id': 'call_lIAvG_QdTAmyzLOpjLGhcA', 'type': 'function', 'function': {'name': 'kb_search', 'arguments': {'query': '权益服务是啥，取消了为什么还有，可以不提供吗？'}}}]}, {'role': 'tool', 'content': '#常用Q&A#\n1. 知识标题: 我取消权益了还要提供权益吗\n 知识目录: 伟大客观通用的知识库>>权益\n 类似问题：a. 我取消权益了还要提供权益吗\n 备选答案: a. 如商家退出所报名的权益，退出生效前已经确认的订单仍应按订单确认时的标准进行履约；退出权益后，用户端不显示权益标签。\n\n2. 知识标题: 当日特惠需要多久才能取消\n 知识目录: 伟大客观通用的知识库>>服务>>价库助手\n 类似问题：a. 价格托管怎么还没取消\n 备选答案: a. 自动调价、自动调房、当日特惠的取消，需要联系商家业务经理协助退出，业务经理提交退出申请后需等待总部审批退出，三个工作日内完成。\n\n3. 知识标题: 查询订单退改政策\n 知识目录: 伟大客观通用的知识库>>订单>>订单问题\n 类似问题：a. 帮我看下这个是可以免费取消的吗\n 备选答案: a. 您可以通过电脑端或者手机端登录商家EBK后台，在订单管理模块找到对应订单后，点击订单详情页查看对应的取消政策。\n\n4. 知识标题: 查询订单取消时间？\n 知识目录: 伟大客观通用的知识库>>订单>>订单问题\n 类似问题：a. 什么啥时候取消的？\n 备选答案: a. 电脑端可以在【交易管理】-【全部订单】中找到对应订单，在订单详情页右上角操作日志中查看退款原因、退款金额、退款时间；\n手机端可以在【订单管理】中找到对应订单后，在订单详情页右上角点击【日志】查看退款原因、退款金额、退款时间\n\n5. 知识标题: 不能帮客取消\n 知识目录: 伟大客观通用的知识库>>订单>>订单问题\n 类似问题：a. 不能帮客取消\n 备选答案: a. 一笔订单只能发起一次协商取消，请务必确认和客人协商一致后发起，若客人仍需取消请联系飞猪平台客服处理', 'tool_call_id': 'call_lIAvG_QdTAmyzLOpjLGhcA'}]
    response_text = "取消权益后，系统仍会显示权益标签，直到订单确认时的标准履约完成。如果不再需要提供权益服务，可以联系业务经理协助退出，退出后将不再显示权益标签。"
    env = tool_node(role='飞小猪', scene='群聊')
    print(env.step(memory, response_text, [], cur_step=1, max_step=3))


    print('\n================ 测试 step() ==================')
    env = tool_node(role='飞小猪', scene='群聊')
    memory = [
        {
            'role': 'system',
            'content': '系统提示'
        },
        {
            'role': 'user',
            'content': '用户提示'
        }
    ]
    response_text = "<tool_call>{\"name\": \"kb_search\", \"arguments\": \"{\\\"query\\\": \\\"修改店铺名称\\\"}\"}</tool_call><tool_call>{\"name\": \"kb_search\", \"arguments\": \"{\\\"query\\\": \\\"修改店铺名称\\\"}\"}</tool_call><tool_call>{\"name\": \"kb_search\", \"arguments\": \"{\\\"query\\\": \\\"修改店铺名称\\\"}\"}</tool_call>"
    print(env.step(memory=memory, response_text=response_text, raw_tool_call_trajectory=[], cur_step=2, max_step=3)) 