"""
VESPER-PO 的采样算子.
去除组内reward方差为0的经验。基于均值 * 方差对batch中的其他非0经验采样来填充去除后的空缺。
"""

from typing import List, Tuple

import numpy as np
import copy

from trinity.buffer.operators import EXPERIENCE_OPERATORS, ExperienceOperator
from trinity.common.experience import Experience, group_by


@EXPERIENCE_OPERATORS.register_module("vesper_po_sampler")
class VesperpoSampler(ExperienceOperator):
    """
    去除组内reward方差为0的经验。基于均值 * 方差对batch中的其他非0经验采样来填充去除后的空缺。
    """

    def __init__(self, alpha: float = 2, temperature: float = 1, threshold: float = 1e-6):
        self.alpha = alpha
        self.temperature = temperature
        self.threshold = threshold

    def process(self, exps: List[Experience]) -> Tuple[List[Experience], dict]:
        """去除组内reward方差为0的经验。基于均值 * 方差对batch中的其他非0经验采样来填充去除后的空缺。"""
        print("[DEBUG] VesperpoSampler： 正在处理一批经验，数量：", len(exps))
        if not exps:
            return exps, {}
        
        exp_groups = self.group_experiences(exps)
        group_mean_var = {}
        max_reward = max([exp.reward for exp in exps]) # batch中reward最大值

        for group_id, group_exps in exp_groups.items():
            rewards = [exp.reward for exp in group_exps]
            mean = np.mean(rewards)
            var = np.var(rewards)
            group_mean_var[group_id] = {
                "mean": mean,
                "var": var,
            }

        #exp_groups = group_by(exps, id_type="task")     
        filtered_group_id = [
            group_id
            for group_id, group_mean_var in group_mean_var.items()
            if group_mean_var["var"] > self.threshold
        ] # 过滤掉方差过低的task后剩余的task
        removed_group_ids = [
            gid for gid in exp_groups.keys()
            if gid not in filtered_group_id
        ]
        print("[DEBUG] VesperpoSampler： 剩余task id：", filtered_group_id)
        print("[DEBUG] VesperpoSampler： 去除task id：", removed_group_ids)
        print("[DEBUG] VesperpoSampler： 去除task id长度：", len(removed_group_ids))
        filter_cnt = len(exp_groups) - len(filtered_group_id) # 去除task数量
        print("[DEBUG] VesperpoSampler： 去除task数量：", filter_cnt)
        

        metrics = {"batch内替换数量": filter_cnt}
        if filter_cnt == 0: # 如果没有去除task，则返回原经验
            return exps, metrics
        elif filter_cnt == len(exp_groups): # 如果所有task都去除，则返回原经验
            return exps, metrics
        else:
            scores = []
            advantage_k = {}
            for group_id in filtered_group_id:
                mean = group_mean_var[group_id]["mean"]
                var = group_mean_var[group_id]["var"]
                score = (max_reward - mean) * var
                scores.append(score)
                advantage_k[group_id] = 1
            
            scores_np = np.array(scores)
            scores_np = scores_np / self.temperature
            exp_scores = np.exp(scores_np)
            probabilities = exp_scores / np.sum(exp_scores)
            
            sampled_group_ids = np.random.choice(
                filtered_group_id,     # 候选集
                size=filter_cnt,       # 要抽取的数量
                replace=True,          # 可重复采样
                p=probabilities        # 每个候选的采样概率
            )
            print("[DEBUG] VesperpoSampler sampled_group_ids：", sampled_group_ids)
            for sample_id in sampled_group_ids:
                advantage_k[sample_id] += 1
            print("[DEBUG] VesperpoSampler advantage_k：", advantage_k)

            advantage_coef = {}
            for group_id in filtered_group_id:
                fz = self.alpha - ((self.alpha - 1) / advantage_k[group_id])
                fm = advantage_k[group_id]
                advantage_coef[group_id] = fz / fm
            print("[DEBUG] VesperpoSampler advantage_coef：", advantage_coef)

            final_exps = []
            for group_id in filtered_group_id:
                for exp in exp_groups[group_id]:
                    exp.info["advantage_coef"] = advantage_coef[group_id]
                    final_exps.append(exp)
            
            for group_id, remove_id in zip(sampled_group_ids, removed_group_ids):
                task_id = exp_groups[remove_id][0].eid.task
                for exp in exp_groups[group_id]:
                    exp_copy = copy.deepcopy(exp)
                    # exp.info["advantage_coef"] = advantage_coef[group_id]
                    exp_copy.eid.task = task_id
                    final_exps.append(exp_copy)
            print("[DEBUG] VesperpoSampler 处理后的exp数量：", len(final_exps))
            return final_exps, metrics
    
    def group_experiences(self, exps):
        return group_by(exps, id_type="task")