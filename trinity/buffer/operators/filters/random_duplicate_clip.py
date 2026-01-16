"""
去除组内reward方差为0的经验。随机采样来填充去除后的空缺。然后使用 VESPERPO clip
"""

from typing import List, Tuple

import numpy as np
import copy

from trinity.buffer.operators import EXPERIENCE_OPERATORS, ExperienceOperator
from trinity.common.experience import Experience, group_by


@EXPERIENCE_OPERATORS.register_module("random_duplicate_clip")
class RandomDuplicateClip(ExperienceOperator):
    """
    去除组内reward方差为0的经验。基于均值 * 方差对batch中的其他非0经验采样来填充去除后的空缺。
    """

    def __init__(self, threshold: float = 1e-6, alpha: float = 2):
        self.threshold = float(threshold)
        self.alpha = float(alpha)

    def process(self, exps: List[Experience]) -> Tuple[List[Experience], dict]:
        """去除组内reward方差为0的经验。基于均值 * 方差对batch中的其他非0经验采样来填充去除后的空缺。"""
        print("[DEBUG] random_duplicate_clip： 正在处理一批经验，数量：", len(exps))
        if not exps:
            return exps, {}
        
        exp_groups = self.group_experiences(exps)
        group_mean_var = {}
        # max_reward = max([exp.reward for exp in exps]) # batch中reward最大值

        for group_id, group_exps in exp_groups.items():
            rewards = [exp.reward for exp in group_exps]
            mean = np.mean(rewards)
            var = np.var(rewards)
            group_mean_var[group_id] = {
                "mean": mean,
                "var": var,
            }
        # print("[DEBUG] random_duplicate_clip： group_mean_var：", group_mean_var)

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

        # max_reward = float('-inf')
        # for group_id in filtered_group_id:
        #     group_exps = exp_groups[group_id]
        #     max_reward = max(max_reward, max([exp.reward for exp in group_exps]))
        # print("[DEBUG] VesperpoSamplerV2： 最大reward：", max_reward)
        # print("[DEBUG] random_duplicate_clip： 剩余task id：", filtered_group_id)
        # print("[DEBUG] random_duplicate_clip： 去除task id：", removed_group_ids)
        # print("[DEBUG] random_duplicate_clip： 去除task id长度：", len(removed_group_ids))
        filter_cnt = len(exp_groups) - len(filtered_group_id) # 去除task数量
        # print("[DEBUG] random_duplicate_clip： 去除task数量：", filter_cnt)
        
        removed_mean_list = []
        for group_id in removed_group_ids:
            removed_mean_list.append(group_mean_var[group_id]["mean"])

        metrics = {
            "batch内替换数量": filter_cnt,
            "去除task reward 均值": np.mean(removed_mean_list),
            "random_duplicate_clip处理前的数量": len(exps)
            }
        if filter_cnt == 0: # 如果没有去除task，则返回原经验
            return exps, metrics
        elif filter_cnt == len(exp_groups): # 如果所有task都去除，则返回原经验
            return exps, metrics
        else:
            probabilities = [1 / len(filtered_group_id)] * len(filtered_group_id)
            sampled_group_ids = np.random.choice(
                filtered_group_id,     # 候选集
                size=filter_cnt,       # 要抽取的数量
                replace=True,          # 可重复采样
                p=probabilities        # 每个候选的采样概率
            )
            # print("[DEBUG] random_duplicate_clip： sampled_group_ids：", sampled_group_ids)

            advantage_k = {}
            for group_id in filtered_group_id:
                advantage_k[group_id] = 1
            
            for sample_id in sampled_group_ids:
                advantage_k[sample_id] += 1
            # print("[DEBUG] VesperpoSamplerV2 advantage_k：", advantage_k)

            advantage_coef = {}
            for group_id in filtered_group_id:
                fz = self.alpha - ((self.alpha - 1) / advantage_k[group_id])
                # fm = advantage_k[group_id]
                advantage_coef[group_id] = fz
            # print("[DEBUG] VesperpoSamplerV2 advantage_coef：", advantage_coef)

            # final_exps = []
            # for group_id in filtered_group_id:
            #     for exp in exp_groups[group_id]:
            #         # exp.info["advantage_coef"] = advantage_coef[group_id]
            #         final_exps.append(exp)
            
            # for group_id, remove_id in zip(sampled_group_ids, removed_group_ids):
            #     task_id = exp_groups[remove_id][0].eid.task # 去除task的id
            #     for exp in exp_groups[group_id]:
            #         exp_copy = copy.deepcopy(exp)
            #         # exp.info["advantage_coef"] = advantage_coef[group_id]
            #         exp_copy.eid.task = task_id
            #         final_exps.append(exp_copy)
                
            
            final_exps = []
            for group_id, group_exps in exp_groups.items():
                if group_id in filtered_group_id:
                    advantage_coef_tmp = advantage_coef[group_id]
                else:
                    advantage_coef_tmp = 1
                for exp in group_exps:
                    exp.info["advantage_coef"] = advantage_coef_tmp
                    final_exps.append(exp)
            
            print("[DEBUG] random duplicate_clip 处理后的exp数量：", len(final_exps))
            metrics.update({
                "random_duplicate_clip处理后的经验数量": len(final_exps)
            })
            return final_exps, metrics
    
    def group_experiences(self, exps):
        return group_by(exps, id_type="task")