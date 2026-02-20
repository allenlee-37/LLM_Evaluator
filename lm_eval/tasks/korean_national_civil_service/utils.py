from textwrap import dedent

replacement_dict = {
    "①": "①",
    "②": "②",
    "③": "③",
    "④": "④",
    "⑤": "⑤",
    "1": "①",
    "2": "②",
    "3": "③",
    "4": "④",
    "5": "⑤"}

def doc_to_text(doc):
    question = doc['문제']
    labels = ["①", "②", "③", "④", "⑤"]
    choices = [f"{labels[i-1]}: {doc.get(f'보기 {i}', {})}" for i in range(1, 6) if doc.get(f'보기 {i}', {})]
    

    input_text = dedent("""
                        당신은 유능한 인공지능 비서입니다. 사용자의 질문에 대한 답을 다음 선택지 ①, ②, ③, ④, ⑤ 중에서 고르세요.
                        """)
    input_text += f"문제: {question}\n"
    input_text += f"보기: {' '.join(choices)}\n"
    input_text += "주어진 보기 중 정답을 고르세요. \n정답:"
    return input_text

# def doc_to_target(doc):
#     answer = doc['정답']
#     return answer
def doc_to_target(doc):
    if doc['정답'] in replacement_dict :
        return replacement_dict[doc.get('정답', {})]
    else : return doc['정답']