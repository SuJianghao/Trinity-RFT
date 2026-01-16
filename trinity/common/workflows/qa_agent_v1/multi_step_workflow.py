# -*- coding: utf-8 -*-
# agentic RL
"""多步工具调用+最终回复为一个轨迹，每个轨迹对应一个reward"""
from typing import List, Optional
import json
import copy
import random
from pprint import pformat
import time
from dataclasses import asdict

from trinity.common.experience import Experience
from trinity.common.models.model import ModelWrapper
from trinity.common.workflows.workflow import WORKFLOWS, MultiTurnWorkflow, Task
from trinity.common.workflows.qa_agent_v1.utils import merge_consecutive_messages
# from trinity.common.workflows.qa_agent_v1.reward.qa_agent_reward import qa_agent_multi_step_reward
from trinity.common.workflows.qa_agent_v1.tool_env import tool_node
from trinity.common.rewards.metric.agent import behavior_eval_qa_agent, behavior_train_qa_agent
from trinity.public_scr.utils import prefix_metric



@WORKFLOWS.register_module("qa—agent_workflow_12-1")
class qa_agent_workflow_12_1(MultiTurnWorkflow):
    """A agenticworkflow for qa-agent task."""
    can_repeat: bool = True
    can_reset: bool = True
    is_async: bool = True

    def __init__(
        self,
        model: ModelWrapper,
        task: Task,
        auxiliary_models: Optional[List] = None,
    ):
        super().__init__(
            model=model,
            task=task,
        )
        self.repeat_times = task.repeat_times
        self.max_env_steps = task.workflow_args.get("max_env_steps", 5)
        #self.llm_eval_client = task.workflow_args.get("llm_eval_client", 'whale')
        self.role, self.scene = self.get_role_scene()
        self.n = task.workflow_args.get("n", 1)
        self.reward_fn = task.reward_fn(
            threshold1=self.task.reward_fn_args.get('threshold1'), 
            threshold2=self.task.reward_fn_args.get('threshold2')
        )
        self.env =  tool_node(role=self.role, scene=self.scene, logger=self.logger)
        self.rollout_args = asdict(self.task.rollout_args)
        self.logger.debug(f"[任务准备] tool_env初始化完成！")


    def reset(self, task: Task):
        self.task = task
        self.repeat_times = task.repeat_times
        self.max_env_steps = task.workflow_args.get("max_env_steps", 5)
        # self.llm_eval_client = task.workflow_args.get("llm_eval_client", 'whale')
        self.role, self.scene = self.get_role_scene()
        self.n = task.workflow_args.get("n", 1)
        self.reward_fn = task.reward_fn(
            threshold1=self.task.reward_fn_args.get('threshold1'), 
            threshold2=self.task.reward_fn_args.get('threshold2')
        )
        self.rollout_args = asdict(task.rollout_args)
        self.env.role, self.env.scene =  self.role, self.scene


    def get_role_scene(self):
        role_scene = self.task.raw_task.get("role&scene")
        return role_scene.split("+")[0], role_scene.split("+")[1]


    async def get_messages_tool(self):
        messages = self.task.raw_task.get("messages")
        tools = self.task.raw_task.get("tools")
        if isinstance(tools, str):
            tools = json.loads(tools)
        return messages, tools


    async def get_model_response(self, messages, tools):
        responses = await self.model.chat_async(messages, tools=tools, **self.rollout_args)
        return responses


    async def get_model_response_text(self, messages, tools):
        return (await self.get_model_response(messages, tools))[0].response_text


    async def generate_env_inference_samples(self, rollout_num) -> List[Experience]:
        # TODO: Make this parallel
        start_time_level = time.time() 
        id = str(self.task.batch_id) + "_" + str(self.task.task_id)
        query_category = self.task.raw_task.get('query类别', '')
        golden_answer = self.task.raw_task.get('answer', '') # 参考答案
        experience_list = []
        cur_messages, tools = await self.get_messages_tool()
        merged_messages = merge_consecutive_messages(cur_messages)
        self.logger.debug(f"{id}[任务准备] merged messages={merged_messages[1:]}") # 不显示system prompt
        self.logger.debug(f"{id}[任务准备] tools={tools}") 

        for rollout_idx in range(rollout_num): # 开始交互
            start_time = time.time() 
            memory = copy.deepcopy(merged_messages)
            raw_tool_call_trajectory = [] # 模型工具调用原始意图

            self.logger.debug(f"[rollout{rollout_idx}]{id}[任务进行] 初始memory={memory[1:]}") # 不显示sys
            self.logger.debug(f"[rollout{rollout_idx}]{id}[任务进行] 初始raw_tool_call_trajectory={raw_tool_call_trajectory}")
            
            for step_idx in range(self.max_env_steps):
                response_text = await self.get_model_response_text(memory, tools) # 获得response
                self.logger.debug(f"[rollout{rollout_idx}step{step_idx}]{id}[任务进行] response_text={response_text}")
                
                memory, stop_interact, task_done, raw_tool_call_trajectory = await self.env.step(memory, response_text, raw_tool_call_trajectory=raw_tool_call_trajectory)  # 获得工具返回信息
                self.logger.debug(f"[rollout{rollout_idx}step{step_idx}]{id}[任务进行] memory={memory[1:]}") # 不显示sys
                self.logger.debug(f"[rollout{rollout_idx}step{step_idx}]{id}[任务进行] stop_interact={stop_interact}")
                self.logger.debug(f"[rollout{rollout_idx}step{step_idx}]{id}[任务进行] task_done={task_done}")
                self.logger.debug(f"[rollout{rollout_idx}step{step_idx}]{id}[任务进行] raw_tool_call_trajectory={raw_tool_call_trajectory}")
                
                if stop_interact:
                    self.logger.debug(f"[rollout{rollout_idx}step{step_idx}]{id}[任务结束] 任务结束！")
                    self.logger.debug(f"[rollout{rollout_idx}step{step_idx}]{id}[任务结束] memory={memory[1:]}") # 不显示sys
                    self.logger.debug(f"[rollout{rollout_idx}step{step_idx}]{id}[任务进行] stop_interact={stop_interact}")
                    self.logger.debug(f"[rollout{rollout_idx}step{step_idx}]{id}[任务进行] task_done={task_done}")
                    self.logger.debug(f"[rollout{rollout_idx}step{step_idx}]{id}[任务结束] raw_tool_call_trajectory={raw_tool_call_trajectory}")
                    break
            
            final_reward, reward_dict = self.reward_fn(memory=memory, raw_tool_call_trajectory=raw_tool_call_trajectory,
            stop_interact=stop_interact, task_done=task_done, reference_answer=golden_answer, query_category=query_category, 
            role=self.role, scene=self.scene) # 计算reward

            self.logger.debug(f"[rollout{rollout_idx}]{id}[任务结束] final_reward={final_reward}")
            self.logger.debug(f"[rollout{rollout_idx}]{id}[任务结束] reward_dict={reward_dict}")

            if self.task.is_eval:
                behavior_dict = behavior_eval_qa_agent(memory=memory, raw_tool_call_trajectory=raw_tool_call_trajectory, 
                stop_interact=stop_interact, task_done=task_done, reference_answer=golden_answer, query_category=query_category,
                role=self.role, scene=self.scene)
            else:
                behavior_dict = behavior_train_qa_agent(memory=memory, raw_tool_call_trajectory=raw_tool_call_trajectory, 
                stop_interact=stop_interact, task_done=task_done, reference_answer=golden_answer, query_category=query_category,
                role=self.role, scene=self.scene)
            
            experience = self.process_messages_to_experience(
                memory, final_reward, info=behavior_dict, tools=tools, temperature=self.rollout_args.get("temperature")
            )
            experience.metrics.update(reward_dict)
            experience.metrics["final_reward"] = final_reward
            experience.info.update({'参考答案': golden_answer})
            end_time = time.time() 
            experience.metrics["执行耗时"] = end_time - start_time
            # print(f"执行耗时：", end_time - start_time)  
            # {"env_rounds": r, "env_done": 1 if done else 0}
            # behavior_dict = bahavior_eval(memory, r, done) # 获得行为指标
            # experience.metrics.update(behavior_dict)
            specific_metric = prefix_metric(cur_metric=experience.metrics, prefix=query_category) # 记录不同类别对应的指标
            experience.metrics.update(specific_metric)

            self.logger.debug(f"[rollout{rollout_idx}]{id}[任务结束] metric_dict={experience.metrics}")
            self.logger.debug(f"[rollout{rollout_idx}]{id}[任务结束] experience={experience}")
            # if random.randint(1, 200) == 1:
            #     print(
            #         f"\n[rollout{rollout_idx}]{id}[rollout结束]\n"
            #         f"memory:\n{pformat(memory)}\n"
            #         f"metrics:\n{pformat(experience.metrics)}\n"
            #         f"experience:\n{pformat(experience)}\n"
            #     )
            experience_list.append(experience)
        # env.close() # Close the env to save cpu memory
        self.logger.debug(f"{id}[任务结束]")
        print("[generate_env_inference_samples] 耗时==", time.time() - start_time_level)

        return experience_list
    

    async def run_async(self) -> List[Experience]:
        rollout_n = self.repeat_times
        # TODO: Make parallel envs
        # env = tool_node(role=self.role, scene=self.scene, logger=self.logger) # 工具交互环境
        
        return await self.generate_env_inference_samples(rollout_n)
