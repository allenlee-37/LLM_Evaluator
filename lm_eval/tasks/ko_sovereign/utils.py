from textwrap import dedent
import random
import numpy as np
from itertools import combinations
import ast

# 변환용 딕셔너리
num_map = {"1": "1", "2": "2", "3": "3", "4": "4"}

# 빈 딕셔너리 생성
replacement_dict = {}

# 가능한 모든 조합을 생성 (1개부터 4개까지)
for i in range(1, 5):
    for combo in combinations(num_map.keys(), i):
        key = ", ".join(combo)  # 키 생성 (예: "1, 2")
        value = ", ".join(num_map[n] for n in combo)  # 값 생성 (예: "①, ②")
        replacement_dict[key] = value

        
def doc_to_text(doc):
    question = doc.get('question', "")
    passage = doc.get('passage', "")
    choice = doc.get('choices', "") # doc.get('option1', "")
    answer_list = ['1', '2', '3', '4']
    input_text = dedent(f"""
                        당신은 유능한 인공지능 비서입니다. 사용자의 질문에 대한 답을 다음 선택지 {answer_list} 중에서 고르세요.
                        """)
    input_text += f"문제: {question}\n"
    input_text += f"{passage}\n"
    input_text += f"보기: {choice}\n"
    input_text += "주어진 보기 중 정답을 고르세요. \n정답:"
    return input_text
# def doc_to_text(doc):
#     question = doc.get('question', "")
#     passage = doc.get('passage', "")
#     choice = doc.get('choices', "") # doc.get('option1', "")
#     answer_list = ['1', '2', '3', '4']
#     input_text = dedent(f"""
#                         You are a capable AI assistant. Please choose the answer to the user's question from the following options: {answer_list}.
#                         """)
#     input_text += f"question: {question}\n"
#     input_text += f"{passage}\n"
#     input_text += f"options: {choice}\n"
#     input_text += "Select the correct answer from the given options. \nAnswer:"
#     return input_text

def doc_to_target(doc):
    return replacement_dict[doc.get('answer', {})]



# ----------- Process Multi-choice -------------
def parse_multi_choice_response(response, all_choices, index2ans):

    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    response = " " + response + " "  # add space to avoid partial match
    candidates = []
    for choice in all_choices:  # e.g., (A) (B) (C) (D)
        if f"{choice}" in response:
            candidates.append(choice)
    pred = candidates 

    return pred

def eval_multi_choice(gold_i, pred_i):
    """
    Evaluate a multiple choice instance.
    """
    correct = False
    pred_i = ", ".join(pred_i) 
    if gold_i == pred_i:
        correct = True
    return correct, pred_i


def process_results(doc, results):
    option_letters = ['1', '2', '3', '4']
    all_choices = option_letters
    index2ans = {index: ans for index, ans in zip(option_letters, option_letters)}
    pred = parse_multi_choice_response(results[0][0], all_choices, index2ans)
    is_correct, final_resps = eval_multi_choice(replacement_dict[doc.get('answer', {})], pred)
    return {"acc": float(is_correct)}