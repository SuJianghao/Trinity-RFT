"""
统计batch内优势为0的样本数
"""

from typing import List, Tuple

import numpy as np
import copy

from trinity.buffer.operators import EXPERIENCE_OPERATORS, ExperienceOperator
from trinity.common.experience import Experience, group_by


@EXPERIENCE_OPERATORS.register_module("count_0_adv")
class CountZeroAdv(ExperienceOperator):
    """
    统计batch内优势为0的样本数
    """

    def __init__(self, threshold: float = 1e-6):
        self.threshold = float(threshold)

    def process(self, exps: List[Experience]) -> Tuple[List[Experience], dict]:
        """去除组内reward方差为0的经验。基于均值 * 方差对batch中的其他非0经验采样来填充去除后的空缺。"""
        print("[DEBUG] count_0_adv： 正在处理一批经验，数量：", len(exps))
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
        # print("[DEBUG] random duplicate： group_mean_var：", group_mean_var)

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
        # print("[DEBUG] random duplicate： 剩余task id：", filtered_group_id)
        # print("[DEBUG] random duplicate： 去除task id：", removed_group_ids)
        # print("[DEBUG] random duplicate： 去除task id长度：", len(removed_group_ids))
        filter_cnt = len(exp_groups) - len(filtered_group_id) # 去除task数量
        # print("[DEBUG] random duplicate： 去除task数量：", filter_cnt)
        
        removed_mean_list = []
        for group_id in removed_group_ids:
            removed_mean_list.append(group_mean_var[group_id]["mean"])

        metrics = {
            "batch内替换数量": filter_cnt,
            "batch内替换占比": filter_cnt / len(exp_groups),
            "去除task reward 均值": np.mean(removed_mean_list),
            "count_0_adv处理前的数量": len(exps)
            }
        
        return exps, metrics
    
    def group_experiences(self, exps):
        return group_by(exps, id_type="task")