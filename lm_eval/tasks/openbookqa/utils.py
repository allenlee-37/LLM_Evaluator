replacement_dict = {
    "A": "①",
    "B": "②",
    "C": "③",
    "D": "④",
    "1": "①",
    "2": "②",
    "3": "③",
    "4": "④"}

answer_label = ["①", "②", "③", "④"]

def doc_to_text(doc):
    choices_list = doc['choices']['text']
    combined_list = [label + " " + choice for label, choice in zip(answer_label, choices_list)]

    prompt = "choose the correct answer that best completes the sentence. Choose from ['①', '②', '③', '④'] \n"
    prompt += doc.get("question_stem", "")
    
    prompt += " ".join(combined_list)
    return prompt

def doc_to_target(doc):
    #"{{7---choices.label.index(answerKey.lstrip())}}"
    target = doc.get("answerKey", "").lstrip()
    return replacement_dict[target]