# -*- coding: utf-8 -*-
"""
@Time ： 2025/3/17 20:17
@Auth ： guangling
@File ：app_init.py
@IDE ：PyCharm
"""
from trinity.config.log_config import setup_logging
from trinity.common.workflows.qa_agent.tools.tpp_client import TPPClient
from trinity.common.workflows.qa_agent.tools.parsers import config_parser
from pathlib import Path


# 获取当前脚本所在的目录
current_dir = Path(__file__).parent

# 构造绝对路径

tpp_client = TPPClient()

def before_init():
    """
    app主程序启动初始化
    """
    # 在程序主入口处调用设置日志的函数
    setup_logging()