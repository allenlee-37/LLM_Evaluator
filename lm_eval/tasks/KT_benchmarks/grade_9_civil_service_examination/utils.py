from textwrap import dedent

def doc_to_text(doc):
    # prompt = "아래 문제에 대한 정답을 보기(①②③④⑤)에서 고르세요.\n"
    question = doc['문제']
    labels = ["①", "②", "③", "④", "⑤"]
    choices = [f"{labels[i-1]}: {doc.get(f'보기 {i}', {})}" for i in range(1, 6) if doc.get(f'보기 {i}', {})]
    
    input_text = dedent("""
                        당신은 유능한 인공지능 비서입니다. 사용자의 질문에 대한 답을 다음 선택지 ①, ②, ③, ④, ⑤ 중에서 고르세요.
                        예: '정답은 () 입니다. 왜냐하면 () 이기 때문입니다.'\n
                        """)
    input_text += f"문제: {question}\n"
    input_text += f"보기: {' '.join(choices)}\n"
    input_text += "주어진 보기 중 정답을 고르세요. \n정답:"
    return input_text

def doc_to_target(doc):
    answer = int(doc['정답'])
    return chr(9311+answer)