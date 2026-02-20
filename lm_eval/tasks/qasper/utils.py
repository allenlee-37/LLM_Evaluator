from functools import partial

from datasets import Dataset


def process_docs(dataset, set_answer_type="bool"):
    # 변환된 dadtaset에서 유지할 컬럼들을 정의합니다.
    # TODO: ✅ full_text 추가
    FEATURES = ["title", "abstract", "full_text", "question", "answer", "answer_type"] # 추가

    def _categorise_answer(answer_blob):
        # answer blob에서 unanswerable, yes_no, free_form_answer, extractive_spans 중 하나를 확인, 
        # answer와 answer_type을 반환합니다. 
        if answer_blob["unanswerable"]:
            answer = "unanswerable"
            answer_type = "unanswerable"
            return answer, answer_type
        elif answer_blob["yes_no"]:
            answer = "yes"
            answer_type = "bool"
            return answer, answer_type
        elif answer_blob["free_form_answer"]:
            answer = answer_blob["free_form_answer"]
            answer_type = "free form answer"
            return answer, answer_type
        elif answer_blob["extractive_spans"]:
            answer = answer_blob["extractive_spans"]
            answer_type = "extractive_spans"
            return answer, answer_type
        elif answer_blob["yes_no"] is False:
            answer = "no"
            answer_type = "bool"
            return answer, answer_type

    def _flatten(doc):
        """Given a `doc`, flatten it out so that each JSON blob
        contains exactly one question and one answer. Logic taken from
        the reference implementation available at
        https://github.com/allenai/qasper-led-baseline/blob/main/scripts/evaluator.py

        'doc'을 title, abstract, question, answer, answer_type 형태로 정리하여 리스트에 저장하는 역할을 합니다. 
        """
        # TODO: ✅ 사용될 object list - title, abstradct, full_text, question, answer, answer_type 등 모두 들어가는지 확인 필요할 것 같음
        # TODO: ✅ full_text 사용하도록 수정? 
        obs_list = {
            "title": [],
            "abstract": [],
            "full_text": [], # 추가
            "question": [],
            "answer": [],
            "answer_type": [],
        }
        title = doc.pop("title")
        abstract = doc.pop("abstract")
        full_text = doc.pop("full_text") # 추가
        for question, answer_list in zip(doc["qas"]["question"], doc["qas"]["answers"]):
            for answer_blob in answer_list["answer"]:
                answer, answer_type = _categorise_answer(answer_blob)
                if answer_type == set_answer_type:
                    obs_list["title"].append(title)
                    obs_list["abstract"].append(abstract)
                    obs_list["full_text"].append(full_text) # 추가
                    obs_list["question"].append(question)
                    obs_list["answer_type"].append(answer_type)
                    if isinstance(answer, list):
                        answer = ", ".join(answer)
                    obs_list["answer"].append(answer)

        return obs_list

    dataset = dataset.map(
        _flatten,
        remove_columns=[key for key in dataset.features.keys() if key not in FEATURES],
    )
    new_dataset = {}
    for key in dataset.features.keys():
        new_dataset[key] = [x for row in dataset[key] for x in row]

    return Dataset.from_dict(new_dataset)


process_docs_bool = partial(process_docs, set_answer_type="bool")
process_docs_freeform = partial(process_docs, set_answer_type="free form answer")

def doc_to_text_bool(doc):
    prompt = "Answer the following question with 'yes' or 'no'\n"     # \nTITLE: {{title}}\nABSTRACT: {{abstract}}\n\nQ: {{question}}\n\nA:"

    title = doc["title"]
    abstract = doc["abstract"]
    full_text = doc["full_text"] # 추가
    question = doc["question"]

    prompt += f"TITLE: {title}\nABSTRACT: {abstract}\n\nFull_text: {full_text}\n\nQ: {question}\n\nA:"
    return prompt

def doc_to_target_bool(doc):
    answer = doc['answer'].lower()
    return answer
