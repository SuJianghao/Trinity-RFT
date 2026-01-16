"""
metric模块的注册逻辑
"""

METRIC_REGISTRY = {}


def register_metric(name):
    """注册函数到全局字典"""
    def decorator(func):
        METRIC_REGISTRY[name] = func
        return func
    return decorator


def get_metric(name):
    """根据函数名取出对应函数对象"""
    if name not in METRIC_REGISTRY:
        raise KeyError(f"{name} not found in metric registry")
    return METRIC_REGISTRY[name]
