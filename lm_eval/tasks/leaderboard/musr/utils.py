import ast
import datasets


def doc_to_choice(doc):
    """
    Convert a doc to a choice.
    """
    return ast.literal_eval(doc["choices"])


DOC_TO_TEXT = "{narrative}\n\n" "{question}\n\n" "{choices}\n" "Answer： Please provide only one letter (A, B, C, D, E, F or G) as the answer, without any additional explanation."

def doc_to_text(doc):
    """
    Convert a doc to text.
    """
    choices = ""
    sel_char=['A','B','C','D','E','F','G']
    for i, choice in enumerate(ast.literal_eval(doc["choices"])):
        target_char=sel_char[i]
        choices += f"({target_char}) {choice}\n"

    text = DOC_TO_TEXT.format(
        narrative=doc["narrative"], question=doc["question"], choices=choices
    )

    return text

def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process_doc(doc):
        sel_char=['A','B','C','D','E','F','G']
        out_doc = {
            "answer_str": sel_char[doc['answer_index']]
        }
        return out_doc

    return dataset.map(_process_doc)
