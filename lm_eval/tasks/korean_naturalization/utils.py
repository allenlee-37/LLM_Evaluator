def doc_to_text(doc):
    prompt = doc['prompt']
    question = doc['문제']
    choices = doc['보기']
    

    input_text = "당신은 유능한 인공지능 비서입니다. 사용자의 질문에 대한 답을 다음 선택지 ①, ②, ③, ④, ㉠, ㉡ 중에서 고르세요."
    input_text += f"문제: {prompt}{question}\n" if prompt else question
    input_text += f"보기: {choices}\n"
    input_text += "주어진 보기 중 정답을 고르세요. \n정답:"
    return input_text