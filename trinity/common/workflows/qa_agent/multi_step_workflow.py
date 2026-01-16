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
from trinity.common.workflows.qa_agent.utils import merge_consecutive_messages
from trinity.common.workflows.qa_agent.reward.qa_agent_reward import qa_agent_multi_step_reward
from trinity.common.rewards.metric.agent import behavior_eval_qa_agent, behavior_train_qa_agent
from trinity.common.workflows.qa_agent.tool_env import tool_node
from trinity.public_scr.utils import prefix_metric



@WORKFLOWS.register_module("qa—agent_workflow_10-3")
class qa_agent_workflow_10_3(MultiTurnWorkflow):
    """A agenticworkflow for qa-agent task."""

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
        self.llm_eval_client = task.workflow_args.get("llm_eval_client", 'whale')
        self.role, self.scene = self.get_role_scene()
        self.n = task.workflow_args.get("n", 1)
        self.rollout_args = asdict(self.task.rollout_args)

    @property
    def asynchronous(self):
        return True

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

    async def generate_env_inference_samples(self, env, rollout_num) -> List[Experience]:
        # TODO: Make this parallel
        print("Generating env inference samples...")
        id = str(self.task.batch_id) + "_" + str(self.task.task_id)
        query_category = self.task.raw_task.get('query类别', '')
        bd_prefer = self.task.raw_task.get('answer', '')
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
                memory, done, raw_tool_call_trajectory = env.step(memory, response_text, raw_tool_call_trajectory=raw_tool_call_trajectory, cur_step=step_idx, max_step=self.max_env_steps) # 获得工具返回信息
                self.logger.debug(f"[rollout{rollout_idx}step{step_idx}]{id}[任务进行] memory={memory[1:]}") # 不显示sys
                self.logger.debug(f"[rollout{rollout_idx}step{step_idx}]{id}[任务进行] done={done}")
                self.logger.debug(f"[rollout{rollout_idx}step{step_idx}]{id}[任务进行] raw_tool_call_trajectory={raw_tool_call_trajectory}")
                if done:
                    self.logger.debug(f"[rollout{rollout_idx}step{step_idx}]{id}[任务结束] 任务结束！")
                    self.logger.debug(f"[rollout{rollout_idx}step{step_idx}]{id}[任务结束] memory={memory[1:]}") # 不显示sys
                    self.logger.debug(f"[rollout{rollout_idx}step{step_idx}]{id}[任务结束] done={done}")
                    self.logger.debug(f"[rollout{rollout_idx}step{step_idx}]{id}[任务结束] raw_tool_call_trajectory={raw_tool_call_trajectory}")
                    break
            final_reward, reward_dict = qa_agent_multi_step_reward(memory, done, query_category=query_category, raw_tool_call_trajectory=raw_tool_call_trajectory,
            role=self.role, scene=self.scene, n=self.n, bd_prefer=bd_prefer) # 计算reward
            self.logger.debug(f"[rollout{rollout_idx}]{id}[任务结束] final_reward={final_reward}")
            self.logger.debug(f"[rollout{rollout_idx}]{id}[任务结束] reward_dict={reward_dict}")
            experience = self.process_messages_to_experience(
                memory, final_reward, info={"env_done": 1 if done else 0}, tools=tools, temperature=self.rollout_args.get("temperature") # reward指标
            )
            experience.metrics.update(reward_dict)
            experience.metrics["final_reward"] = final_reward
            #experience.metrics[query_category + "_final_reward"] = final_reward
            end_time = time.time() 
            experience.metrics["执行耗时"] = end_time - start_time
            specific_metric = prefix_metric(cur_metric=experience.metrics, prefix=query_category) # 记录不同类别对应的指标
            experience.metrics.update(specific_metric)
            # print(f"执行耗时：", end_time - start_time)  
            # {"env_rounds": r, "env_done": 1 if done else 0}
            # behavior_dict = bahavior_eval(memory, r, done) # 获得行为指标
            # experience.metrics.update(behavior_dict)
            self.logger.debug(f"[rollout{rollout_idx}]{id}[任务结束] experience={experience}")
            # if random.randint(1, 200) == 1:
            #     print(
            #         f"\n[rollout{rollout_idx}]{id}[rollout结束]\n"
            #         f"memory:\n{pformat(memory)}\n"
            #         f"metrics:\n{pformat(experience.metrics)}\n"
            #         f"experience:\n{pformat(experience)}\n"
            #     )
            experience_list.append(experience)
        env.close() # Close the env to save cpu memory
        self.logger.debug(f"{id}[任务结束] tool_env销毁完成！")

        return experience_list
    
    async def run_async(self) -> List[Experience]:
        rollout_n = self.repeat_times
        # TODO: Make parallel envs
        env = tool_node(role=self.role, scene=self.scene, logger=self.logger) # 工具交互环境
        self.logger.debug(f"[任务准备] tool_env初始化完成！")
        
        return await self.generate_env_inference_samples(env, rollout_n)
