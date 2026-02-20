import os

def doc_to_text(doc):
    apply_chat_tamplate = os.environ.get("APPLY_CHAT_TEMPLATE", "False")
    question = doc.get('question', "")
    A = doc.get('A', "")
    B = doc.get('B', "")
    C = doc.get('C', "")
    D = doc.get('D', "")
    if apply_chat_tamplate.lower() == "true":
        text = f"{question.strip()}\nA. {A}\nB. {B}\nC. {C}\nD. {D}\n정답은 설명 없이 A, B, C, D 보기 중 하나만 선택하여 알파벳 하나만 출력하시오."
        return text   
    else:
        text = f"{question.strip()}\nA. {A}\nB. {B}\nC. {C}\nD. {D}\n정답:"
        return text

    
