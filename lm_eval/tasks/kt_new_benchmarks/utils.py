from textwrap import dedent
import re

replacement_dict = {
    "A": "A",
    "B": "B",
    "C": "C",
    "D": "D",
    "1": "A",
    "2": "B",
    "3": "C",
    "4": "D"}

def replace_match(text):
    text.strip()
    for key, value in replacement_dict.items():
        if text.startswith(key):
            return value + text[1:]
        else: 
            return text
        
def doc_to_text(doc):
    if doc.get('id', "")[:2] in ('kh', 'kl', 'kx', 'kr'):
        question = doc.get('context', "") 
        choice = replace_match(doc.get('option1', "")) # doc.get('option1', "")
        choice += replace_match(doc.get('option2', ""))
        choice += replace_match(doc.get('option3', ""))
        choice += replace_match(doc.get('option4', "")) 

        answer_list = ['A', 'B', 'C', 'D']
        input_text = dedent(f"""
                            당신은 유능한 인공지능 비서입니다. 사용자의 질문에 대한 답을 다음 선택지 {answer_list} 중에서 고르세요.
                            """)
        input_text += f"문제: {question}\n"
        input_text += f"보기: {choice}\n"
        input_text += "주어진 보기 중 정답을 고르세요. \n정답:"
        return input_text
    
    else:
        question = "문법과 문맥을 고려했을 때, 주어진 단어를 사용하여 만든 다음 문장 보기 중 가장 자연스러운 문장을 골라 알파벳을 반환하세요."
        special_numbers = ['A', 'B', 'C', 'D']

        choices = [f"{special_numbers[i]} {choice}" for i, choice in enumerate(doc["choices"])]
        choice = "\n".join(choices)

        input_text = dedent(f"""
                            당신은 유능한 인공지능 비서입니다. 사용자의 질문에 대한 답을 다음 선택지 {special_numbers} 중에서 고르세요.
                            """)
        input_text += f"{question}\n"
        input_text += f"보기: {choice}\n"
        input_text += "주어진 보기 중 정답을 고르세요. \n정답:"
        return input_text

def doc_to_target(doc):
    return replacement_dict[doc.get('answer', {})]