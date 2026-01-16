# -*- coding: utf-8 -*-
"""
@Time ： 2025/3/25 11:51
@Auth ： guangling
@File ：parsers.py
@IDE ：PyCharm
"""
# -*- coding: utf-8 -*-
"""
@Time ： 2024/9/2 11:29
@Auth ： guangling
@File ：parsers.py
@IDE ：PyCharm
"""
import logging
import json
import yaml
from typing import *
from pathlib import Path
from copy import deepcopy
from configparser import ConfigParser


def num_eval(data):
    """
    便捷的字符串转数字工具。
    递归遍历整个data字典，将所有形式为数字格式的字符串转换为数字，将形式为True/False的字符串转换为True/False。
    """
    def _num_eval(string):
        if string in ("True", "true"):
            return True
        elif string in ("False", "false"):
            return False
        else:
            try:
                return int(string)
            except ValueError:
                try:
                    return float(string)
                except ValueError:
                    return string

    if isinstance(data, dict):
        new_data = {k: _num_eval(v) for k, v in data.items()}
    elif isinstance(data, list):
        new_data = [_num_eval(v) for v in data]
    else:
        new_data = _num_eval(data)

    return new_data


def update_value(data, key, value):
    """
    递归遍历整个data字典，找到与第一个key同名的键并修改为value。
    与普通的update方法差别是，本方法会搜索字典的任意层级，并在匹配失败时发出警告。例如:
    # >>> data = {"a":"123", "b":{"cc":"hello", "dd":"world"}}
    # >>> update_value(data, "cc", "happy")
    # >>> data
    # {"a":"123", "b":{"cc":"happy", "dd":"world"}}
    """

    def _update_value(data, key, value):
        if isinstance(data, dict):
            for k, v in data.items():
                if k == key:
                    data[k] = value
                    return True
                elif _update_value(v, key, value):
                    return True
                else:
                    pass
            return False
        else:
            return False

    found = _update_value(data, key, value)
    if not found:
        logging.warning(f"update_value方法：字典未找到键名'{key}'，更新失败。")


def update_dict(a, b):
    """
    递归遍历整个a字典，将其结构复制给b字典。
    具体而言，是将a字典的每个键值更新到b字典中，若a、b中存在同键名的多层字典，则递归地将子级中的键值也更新。例如：
    # >>> a = {"a":"123", "b":{"cc":"hello"}, "c":{"ee":"thank you"}}
    # >>> b = {"a":"12", "b":{"cc":"happy", "dd":"world"}, "x":{"y":"z"}}
    # >>> update_dict(a, b)
    # >>> b
    # {"a":"123", "b":{"cc":"hello", "dd":"world"}, "c":{"ee":"thank you"}, "x":{"y":"z"}}
    """
    for key, value in a.items():
        if isinstance(value, dict):
            if key not in b:
                b[key] = {}
            update_dict(value, b[key])
        else:
            b[key] = deepcopy(value)


def find_all_value(data, key, mode="internal") -> list:
    """
    递归遍历整个字典data，找出所有键名中包含key的键并返回所有对应值的列表，mode用于指定匹配模式。
    支持如下模式：
    internal: 搜索所有包含key的键
    start: 搜索所有以key开头的键
    end: 搜索所有以key结尾的键
    re: TODO: 正则匹配
    """
    value_list = []

    def _find_all_value(dd, kk):
        for k, v in dd.items():
            if not isinstance(v, dict):
                is_match = False
                if mode == "internal":
                    is_match = kk in k
                elif mode == "start":
                    is_match = k.startswith(kk)
                elif mode == "end":
                    is_match = k.endswith(kk)
                else:
                    pass
                if is_match:
                    value_list.append(deepcopy(v))
            else:
                _find_all_value(v, kk)

    _find_all_value(data, key)
    return value_list


def config_parser(path: Union[str, Path], mode=None) -> Union[Dict, ConfigParser]:
    """解析ini/json/yaml配置文件，返回字典"""
    cfg_path = path
    try:
        with open(cfg_path) as fp:
            if cfg_path.suffix == ".json" or mode == "json":
                config = json.load(fp)
            elif cfg_path.suffix == ".ini" or mode == "ini":
                _config = ConfigParser()
                _config.read_file(fp)
                config = dict(_config._sections)
                for key in config:
                    config[key] = dict(config[key])
            elif cfg_path.suffix in (".yaml", ".yml") or mode in ("yaml", "yml"):
                config = yaml.safe_load(fp)
            else:
                raise ValueError()
    except FileNotFoundError:
        logging.error("指定的文件名或路径错误。")
        raise FileNotFoundError
    except ValueError:
        logging.error("配置文件格式不正确（必须为ini/json/yaml格式）。")
        raise ValueError
    except Exception as e:
        logging.error(f"加载配置文件失败：{e}")
        raise RuntimeError()
    return config


def rule_parser(path):
    pass


if __name__ == "__main__":
    # config1 = config_parser("../../config/examples/tpp_service_example.ini")
    # config2 = config_parser("../../config/examples/tpp_service_example.yaml")
    # config1["ODPS"]["output_schema"] = json.loads(config1["ODPS"]["output_schema"])
    # config2["odps"]["output_schema"] = json.loads(config2["odps"]["output_schema"])
    # print(config1)
    # print(config2)
    config1 = config_parser("../config/rules.yaml")
    print(config1.keys())
