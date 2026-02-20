from textwrap import dedent

def doc_to_text(doc):
    # TODO: 문제안내, 문제, 보기 등 컬럼 연결 확인 필요 
    question = doc['문제']
    choice = doc.get('선택 1', {})
    choice += doc.get('선택 2', {})
    choice += doc.get('선택 3', {})
    choice += doc.get('선택 4', {})
    choice += doc.get('선택 5', {})
    

    input_text = dedent("""
                        당신은 유능한 인공지능 비서입니다. 사용자의 질문에 대한 답을 다음 선택지 ①, ②, ③, ④, ⑤ 중에서 고르세요.
                        예: '정답은 () 입니다. 왜냐하면 () 이기 때문입니다.'\n
                        """)
    input_text += f"문제: {question}\n"
    input_text += f"보기: {' '.join(choice)}\n"
    input_text += "주어진 보기 중 정답을 고르세요. \n정답:"
    return input_text
