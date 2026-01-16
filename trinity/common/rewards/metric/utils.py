"""
计算metric，共用的逻辑
"""

import re
import string
import random



def extract_solution(solution_str):
    """
    Extract the equation from the solution string.
    提取出<answer></answer>中的内容
    """
    

    answer_pattern = r'<answer>(.*?)</answer>'
    match = re.finditer(answer_pattern, solution_str, re.DOTALL)
    matches = list(match)
    
    # If there are 0 or exactly 1 matches, return None
    if len(matches) == 0:
        return None
    
    # If there are 1 or more matches, return the last one
    return matches[-1].group(1).strip()


def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))

























