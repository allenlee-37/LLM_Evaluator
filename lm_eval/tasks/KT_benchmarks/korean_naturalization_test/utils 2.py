def doc_to_text(doc):
    prompt = doc['prompt']
    question = doc['문제']
    choices = doc['보기']
    
    input_text = f"문제: {prompt}{question}\n" if prompt else question
    input_text += f"보기: {choices}\n"
    input_text += "주어진 보기 중 정답을 고르세요. \n정답:"
    return input_text