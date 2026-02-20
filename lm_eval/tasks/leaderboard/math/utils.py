# Allen Lee version
import re
import signal
from typing import Dict, List, Optional
import csv 
import datasets

from lm_eval.utils import eval_logger


try:
    import sympy
    from sympy.parsing.latex import parse_latex
except ModuleNotFoundError:
    raise ModuleNotFoundError(
        "`sympy` is required for generating translation task prompt templates. \
please install sympy via pip install lm-eval[math] or pip install -e .[math]",
    )


INVALID_ANSWER = "[invalidanswer]"
# taken from
# https://github.com/wellecks/lm-evaluation-harness/blob/master/lm_eval/tasks/minerva_math.py
def doc_to_text(doc: dict) -> str:
    return "Problem:" + "\n" + doc["problem"] + "\n\n" + "Solution:"


def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process_doc(doc: dict) -> dict:
        out_doc = {
            "problem": doc["problem"],
            "solution": doc["solution"],
            "answer": normalize_final_answer(
                remove_boxed(last_boxed_only_string(doc["solution"]))
            ),
        }
        if getattr(doc, "few_shot", None) is not None:
            out_doc["few_shot"] = True
        return out_doc
    dataset = dataset.map(_process_doc)
    
    # level 5 문제만 추출
    level_5_dataset = dataset.filter(lambda x: x["level"] == "Level 5") 
    return level_5_dataset


def list_fewshot_samples() -> list[dict]:
    return [
        {
            "problem": "Find the domain of the expression  $\\frac{\\sqrt{x-2}}{\\sqrt{5-x}}$.}",
            "solution": "The expressions inside each square root must be non-negative. Therefore, $x-2 \\ge 0$, so $x\\ge2$, and $5 - x \\ge 0$, so $x \\le 5$. Also, the denominator cannot be equal to zero, so $5-x>0$, which gives $x<5$. Therefore, the domain of the expression is $\\boxed{[2,5)}$.\nFinal Answer: The final answer is $[2,5)$. I hope it is correct.",
            "few_shot": "1",
        },
        {
            "problem": "If $\\det \\mathbf{A} = 2$ and $\\det \\mathbf{B} = 12,$ then find $\\det (\\mathbf{A} \\mathbf{B}).$",
            "solution": "We have that $\\det (\\mathbf{A} \\mathbf{B}) = (\\det \\mathbf{A})(\\det \\mathbf{B}) = (2)(12) = \\boxed{24}.$\nFinal Answer: The final answer is $24$. I hope it is correct.",
            "few_shot": "1",
        },
        {
            "problem": "Terrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, how many times must Terrell lift them in order to lift the same total weight?",
            "solution": "If Terrell lifts two 20-pound weights 12 times, he lifts a total of $2\\cdot 12\\cdot20=480$ pounds of weight.  If he lifts two 15-pound weights instead for $n$ times, he will lift a total of $2\\cdot15\\cdot n=30n$ pounds of weight.  Equating this to 480 pounds, we can solve for $n$:\n\\begin{align*}\n30n&=480\\\n\\Rightarrow\\qquad n&=480/30=\\boxed{16}\n\\end{align*}\nFinal Answer: The final answer is $16$. I hope it is correct.",
            "few_shot": "1",
        },
        {
            "problem": "If the system of equations\n\n\\begin{align*}\n6x-4y&=a,\\\n6y-9x &=b.\n\\end{align*}has a solution $(x, y)$ where $x$ and $y$ are both nonzero,\nfind $\\frac{a}{b},$ assuming $b$ is nonzero.",
            "solution": "If we multiply the first equation by $-\\frac{3}{2}$, we obtain\n\n$$6y-9x=-\\frac{3}{2}a.$$Since we also know that $6y-9x=b$, we have\n\n$$-\\frac{3}{2}a=b\\Rightarrow\\frac{a}{b}=\\boxed{-\\frac{2}{3}}.$$\nFinal Answer: The final answer is $-\\frac{2}{3}$. I hope it is correct.",
            "few_shot": "1",
        },
    ]

from lm_eval.__main__ import setup_parser
import os

parser = setup_parser()
args = parser.parse_args()
model_args = args.model_args
model_name = model_args.split("=")[1]
task_name = args.tasks

import time
current_time_for_saving = time.time()
# result 를 수정하는 함수
def process_results(doc: dict, resps: List[str]) -> Dict[str, int]:
    resp = resps[0] #  응답을 의미함
    print(f"resp: {resp}")
    # print('resp', resp)
    unnormalized_answer = get_unnormalized_answer(resp) # 여기서 1차로 응답 추출
    print(f"unnormalized_answer: {unnormalized_answer}")
    filtered_resp = normalize_final_answer(unnormalized_answer) # 정규화 하는 부분
    print(f'normalized_final_answer: {filtered_resp}')
    if filtered_resp == INVALID_ANSWER:
        return {"exact_match": 0}
    print(f'answer: {doc["answer"]}')

    # if answer == doc["answer"] or is_equiv(answer, doc["answer"]):
    if filtered_resp == doc['answer'] or is_equiv(filtered_resp, doc['answer']):
        retval = 1
    else:
        retval = 0

    print(f'score: {retval}')

    math_result = {
        "resp": resps,
        "unnormalized_answer": unnormalized_answer,
        "normalized_final_answer": filtered_resp,
        "answer": doc["answer"],
        "score": retval
    }

    print("math_result: ", math_result)

    # ✅ CSV 파일 경로
    csv_file = f"output/{model_name}/{task_name}_{current_time_for_saving}.csv"

    try:
        # ✅ 파일이 이미 존재하는지 확인
        file_exists = os.path.isfile(csv_file)

        # ✅ "a" 모드 (append)로 파일을 열어 새로운 row 추가
        with open(csv_file, mode="a", newline="", encoding="utf-8") as file:
            fieldnames = math_result.keys()
            writer = csv.DictWriter(file, fieldnames=fieldnames)

            # ✅ 파일이 처음 생성될 경우 헤더를 작성
            if not file_exists:
                writer.writeheader()

            # ✅ 새로운 행(row) 추가
            writer.writerow(math_result)

    except Exception as e:
        print(f"CSV 저장 중 오류 발생: {e}")

    # ✅ 기존 반환 값 유지
    return {
        "exact_match": retval,
    }


def last_boxed_only_string(string: str) -> Optional[str]:
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        retval = None
    else:
        retval = string[idx : right_brace_idx + 1]

    return retval


def remove_boxed(s: str) -> str:
    try:
        if "\\boxed " in s:
            left = "\\boxed "
            assert s[: len(left)] == left
            return s[len(left) :]

        left = "\\boxed{"

        assert s[: len(left)] == left
        assert s[-1] == "}"
        return s[len(left) : -1]
    except AssertionError:
        return INVALID_ANSWER


class timeout:
    def __init__(self, seconds=1, error_message="Timeout"):
        self.seconds = seconds
        self.error_message = error_message

    def handle_timeout(self, signum, frame):
        raise TimeoutError(self.error_message)

    def __enter__(self):
        signal.signal(signal.SIGALRM, self.handle_timeout)
        signal.alarm(self.seconds)

    def __exit__(self, type, value, traceback):
        signal.alarm(0)


def is_equiv(x1: str, x2: str) -> bool:
    """
    x1 and x2 are normalized latex string
    """
    try:
        with timeout(seconds=1):
            try:
                parsed_x1 = parse_latex(x1)
                parsed_x2 = parse_latex(x2)
            except (
                sympy.parsing.latex.errors.LaTeXParsingError,
                sympy.SympifyError,
                TypeError,
            ):
                eval_logger.debug(f"couldn't parse one of {x1} or {x2}")
                return False

            try:
                diff = parsed_x1 - parsed_x2
            except TypeError:
                eval_logger.debug(f"couldn't subtract {x1} and {x2}")
                return False

            try:
                if sympy.simplify(diff) == 0:
                    return True
                else:
                    return False
            except ValueError:
                eval_logger.debug(
                    f"Had some trouble simplifying when comparing {x1} and {x2}"
                )
    except TimeoutError:
        eval_logger.debug(f"Timed out comparing {x1} and {x2}")
        return False
    except ImportError as e:
        eval_logger.error(e)
        raise
    except Exception as e:
        eval_logger.debug(f"Failed comparing {x1} and {x2} with {e}")
        return False

def get_unnormalized_answer(text: str) -> str:
    # 전처리
    text = text.replace(":", " ")
    text = text.replace("\n", " ")
    text = re.sub(r'\s+', ' ', text)
    text = text.replace('[', '').replace(']', '')
    text = re.sub(r"\$|\\\(|\\\)|\\\[|\\\]", "", text)

    # 1. boxed 먼저 시도
    boxed = last_boxed_only_string(text)
    if boxed:
        filtered_resp = remove_boxed(boxed)
    else:
        # 2. 없으면 "answer is ..." fallback
        match = re.search(r'answer is\s*(.*)', text, re.DOTALL)
        if match:
            filtered_resp = match.group(1).strip()
        else:
            filtered_resp = text

    # 마지막 마침표만 제거
    if filtered_resp.endswith("."):
        filtered_resp = filtered_resp[:-1]

    return filtered_resp.replace(" ", "")



SUBSTITUTIONS = [
    ("an ", ""),
    ("a ", ""),
    (".$", "$"),
    ("\\$", ""),
    (r"\ ", ""),
    (" ", ""),
    ("mbox", "text"),
    (",\\text{and}", ","),
    ("\\text{and}", ","),
    ("\\text{m}", "\\text{}"),
]
REMOVED_EXPRESSIONS = [
    "square",
    "ways",
    "integers",
    "dollars",
    "mph",
    "inches",
    "ft",
    "hours",
    "km",
    "units",
    "\\ldots",
    "sue",
    "points",
    "feet",
    "minutes",
    "digits",
    "cents",
    "degrees",
    "cm",
    "gm",
    "pounds",
    "meters",
    "meals",
    "edges",
    "students",
    "childrentickets",
    "multiples",
    "\\text{s}",
    "\\text{.}",
    "\\text{\ns}",
    "\\text{}^2",
    "\\text{}^3",
    "\\text{\n}",
    "\\text{}",
    r"\mathrm{th}",
    r"^\circ",
    r"^{\circ}",
    r"\;",
    r",\!",
    "{,}",
    '"',
    "\\dots",
    "\\",
    "{",
    "}",
    "boxed",
    "-",
    ".Ihopeitiscorrect.",
    ".Ihopeitiscorrect",
    "Thefinalansweris"
]


def normalize_final_answer(final_answer: str) -> str:
    """
    Normalize a final answer to a quantitative reasoning question.

    Copied character for character from appendix D of Lewkowycz et al. (2022)
    """
    final_answer = final_answer.split("=")[-1]

    for before, after in SUBSTITUTIONS:
        final_answer = final_answer.replace(before, after)
    for expr in REMOVED_EXPRESSIONS:
        final_answer = final_answer.replace(expr, "")

    # Extract answer that is in LaTeX math, is bold,
    # is surrounded by a box, etc.
    final_answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", final_answer)
    final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", final_answer)

    # Normalize shorthand TeX:
    #  \fracab -> \frac{a}{b}
    #  \frac{abc}{bef} -> \frac{abc}{bef}
    #  \fracabc -> \frac{a}{b}c
    #  \sqrta -> \sqrt{a}
    #  \sqrtab -> sqrt{a}b
    final_answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", final_answer)
    final_answer = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", final_answer)
    final_answer = final_answer.replace("$", "")

    # Normalize 100,000 -> 100000
    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")

    return final_answer

# # Eleuther AI Version
# import logging
# import re
# import signal
# from typing import Dict, List, Optional

# import datasets


# eval_logger = logging.getLogger(__name__)

# try:
#     import sympy
#     from sympy.parsing.latex import parse_latex
# except ModuleNotFoundError:
#     raise ModuleNotFoundError(
#         "`sympy` is required for generating translation task prompt templates. \
# please install sympy via pip install lm-eval[math] or pip install -e .[math]",
#     )

# INVALID_ANSWER = "[invalidanswer]"


# # taken from
# # https://github.com/wellecks/lm-evaluation-harness/blob/master/lm_eval/tasks/minerva_math.py
# def doc_to_text(doc: dict) -> str:
#     return "Problem:" + "\n" + doc["problem"] + "\n\n" + "Solution:"


# def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
#     def _process_doc(doc: dict) -> dict:
#         out_doc = {
#             "problem": doc["problem"],
#             "solution": doc["solution"],
#             "answer": normalize_final_answer(
#                 remove_boxed(last_boxed_only_string(doc["solution"]))
#             ),
#         }
#         if getattr(doc, "few_shot", None) is not None:
#             out_doc["few_shot"] = True
#         return out_doc

#     # return dataset.filter(lambda x: x["level"] == "Level 5").map(_process_doc)
#     # MATH 전체 돌리기 위한 코드
#     return dataset.map(_process_doc)


# def list_fewshot_samples() -> list[dict]:
#     return [
#         {
#             "problem": "Find the domain of the expression  $\\frac{\\sqrt{x-2}}{\\sqrt{5-x}}$.}",
#             "solution": "The expressions inside each square root must be non-negative. Therefore, $x-2 \\ge 0$, so $x\\ge2$, and $5 - x \\ge 0$, so $x \\le 5$. Also, the denominator cannot be equal to zero, so $5-x>0$, which gives $x<5$. Therefore, the domain of the expression is $\\boxed{[2,5)}$.\nFinal Answer: The final answer is $[2,5)$. I hope it is correct.",
#             "few_shot": "1",
#             "level": "Level 5",
#         },
#         {
#             "problem": "If $\\det \\mathbf{A} = 2$ and $\\det \\mathbf{B} = 12,$ then find $\\det (\\mathbf{A} \\mathbf{B}).$",
#             "solution": "We have that $\\det (\\mathbf{A} \\mathbf{B}) = (\\det \\mathbf{A})(\\det \\mathbf{B}) = (2)(12) = \\boxed{24}.$\nFinal Answer: The final answer is $24$. I hope it is correct.",
#             "few_shot": "1",
#             "level": "Level 5",
#         },
#         {
#             "problem": "Terrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, how many times must Terrell lift them in order to lift the same total weight?",
#             "solution": "If Terrell lifts two 20-pound weights 12 times, he lifts a total of $2\\cdot 12\\cdot20=480$ pounds of weight.  If he lifts two 15-pound weights instead for $n$ times, he will lift a total of $2\\cdot15\\cdot n=30n$ pounds of weight.  Equating this to 480 pounds, we can solve for $n$:\n\\begin{align*}\n30n&=480\\\n\\Rightarrow\\qquad n&=480/30=\\boxed{16}\n\\end{align*}\nFinal Answer: The final answer is $16$. I hope it is correct.",
#             "few_shot": "1",
#             "level": "Level 5",
#         },
#         {
#             "problem": "If the system of equations\n\n\\begin{align*}\n6x-4y&=a,\\\n6y-9x &=b.\n\\end{align*}has a solution $(x, y)$ where $x$ and $y$ are both nonzero,\nfind $\\frac{a}{b},$ assuming $b$ is nonzero.",
#             "solution": "If we multiply the first equation by $-\\frac{3}{2}$, we obtain\n\n$$6y-9x=-\\frac{3}{2}a.$$Since we also know that $6y-9x=b$, we have\n\n$$-\\frac{3}{2}a=b\\Rightarrow\\frac{a}{b}=\\boxed{-\\frac{2}{3}}.$$\nFinal Answer: The final answer is $-\\frac{2}{3}$. I hope it is correct.",
#             "few_shot": "1",
#             "level": "Level 5",
#         },
#     ]


# def process_results(doc: dict, results: List[str]) -> Dict[str, int]:
#     candidates = results[0]

#     unnormalized_answer = get_unnormalized_answer(candidates)
#     answer = normalize_final_answer(unnormalized_answer)

#     if answer == INVALID_ANSWER:
#         return {"exact_match": 0}

#     if answer.strip() == doc["answer"].strip() or is_equiv(answer, doc["answer"]):
#         retval = 1
#     else:
#         retval = 0

#     results = {
#         "exact_match": retval,
#     }
#     return results


# def last_boxed_only_string(string: str) -> Optional[str]:
#     idx = string.rfind("\\boxed")
#     if "\\boxed " in string:
#         return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
#     if idx < 0:
#         idx = string.rfind("\\fbox")
#         if idx < 0:
#             return None

#     i = idx
#     right_brace_idx = None
#     num_left_braces_open = 0
#     while i < len(string):
#         if string[i] == "{":
#             num_left_braces_open += 1
#         if string[i] == "}":
#             num_left_braces_open -= 1
#             if num_left_braces_open == 0:
#                 right_brace_idx = i
#                 break
#         i += 1

#     if right_brace_idx is None:
#         retval = None
#     else:
#         retval = string[idx : right_brace_idx + 1]

#     return retval


# def remove_boxed(s: str) -> str:
#     try:
#         if "\\boxed " in s:
#             left = "\\boxed "
#             assert s[: len(left)] == left
#             return s[len(left) :]

#         left = "\\boxed{"

#         assert s[: len(left)] == left
#         assert s[-1] == "}"
#         return s[len(left) : -1]
#     except AssertionError:
#         return INVALID_ANSWER


# class timeout:
#     def __init__(self, seconds=1, error_message="Timeout"):
#         self.seconds = seconds
#         self.error_message = error_message

#     def handle_timeout(self, signum, frame):
#         raise TimeoutError(self.error_message)

#     def __enter__(self):
#         signal.signal(signal.SIGALRM, self.handle_timeout)
#         signal.alarm(self.seconds)

#     def __exit__(self, type, value, traceback):
#         signal.alarm(0)


# def is_equiv(x1: str, x2: str) -> bool:
#     """
#     x1 and x2 are normalized latex string
#     """
#     try:
#         with timeout(seconds=1):
#             try:
#                 parsed_x1 = parse_latex(x1)
#                 parsed_x2 = parse_latex(x2)
#             except (
#                 sympy.parsing.latex.errors.LaTeXParsingError,
#                 sympy.SympifyError,
#                 TypeError,
#             ):
#                 eval_logger.debug(f"couldn't parse one of {x1} or {x2}")
#                 return False

#             try:
#                 diff = parsed_x1 - parsed_x2
#             except TypeError:
#                 eval_logger.debug(f"couldn't subtract {x1} and {x2}")
#                 return False

#             try:
#                 if sympy.simplify(diff) == 0:
#                     return True
#                 else:
#                     return False
#             except ValueError:
#                 eval_logger.debug(
#                     f"Had some trouble simplifying when comparing {x1} and {x2}"
#                 )
#     except TimeoutError:
#         eval_logger.debug(f"Timed out comparing {x1} and {x2}")
#         return False
#     except ImportError as e:
#         eval_logger.error(e)
#         raise
#     except Exception as e:
#         eval_logger.debug(f"Failed comparing {x1} and {x2} with {e}")
#         return False


# def get_unnormalized_answer(text: str) -> str:
#     end_seq = "I hope it is correct."
#     text += end_seq
#     match = re.search(
#         r"Final Answer: The final answer is(.*?). I hope it is correct.",
#         text,
#     )
#     if match:
#         return match.group(1).strip()
#     else:
#         return INVALID_ANSWER


# SUBSTITUTIONS = [
#     ("an ", ""),
#     ("a ", ""),
#     (".$", "$"),
#     ("\\$", ""),
#     (r"\ ", ""),
#     (" ", ""),
#     ("mbox", "text"),
#     (",\\text{and}", ","),
#     ("\\text{and}", ","),
#     ("\\text{m}", "\\text{}"),
# ]
# REMOVED_EXPRESSIONS = [
#     "square",
#     "ways",
#     "integers",
#     "dollars",
#     "mph",
#     "inches",
#     "ft",
#     "hours",
#     "km",
#     "units",
#     "\\ldots",
#     "sue",
#     "points",
#     "feet",
#     "minutes",
#     "digits",
#     "cents",
#     "degrees",
#     "cm",
#     "gm",
#     "pounds",
#     "meters",
#     "meals",
#     "edges",
#     "students",
#     "childrentickets",
#     "multiples",
#     "\\text{s}",
#     "\\text{.}",
#     "\\text{\ns}",
#     "\\text{}^2",
#     "\\text{}^3",
#     "\\text{\n}",
#     "\\text{}",
#     r"\mathrm{th}",
#     r"^\circ",
#     r"^{\circ}",
#     r"\;",
#     r",\!",
#     "{,}",
#     '"',
#     "\\dots",
# ]


# def normalize_final_answer(final_answer: str) -> str:
#     """
#     Normalize a final answer to a quantitative reasoning question.

#     Copied character for character from appendix D of Lewkowycz et al. (2022)
#     """
#     final_answer = final_answer.split("=")[-1]

#     for before, after in SUBSTITUTIONS:
#         final_answer = final_answer.replace(before, after)
#     for expr in REMOVED_EXPRESSIONS:
#         final_answer = final_answer.replace(expr, "")

#     # Extract answer that is in LaTeX math, is bold,
#     # is surrounded by a box, etc.
#     final_answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", final_answer)
#     final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
#     final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
#     final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)
#     final_answer = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", final_answer)

#     # Normalize shorthand TeX:
#     #  \fracab -> \frac{a}{b}
#     #  \frac{abc}{bef} -> \frac{abc}{bef}
#     #  \fracabc -> \frac{a}{b}c
#     #  \sqrta -> \sqrt{a}
#     #  \sqrtab -> sqrt{a}b
#     final_answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", final_answer)
#     final_answer = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", final_answer)
#     final_answer = final_answer.replace("$", "")

#     # Normalize 100,000 -> 100000
#     if final_answer.replace(",", "").isdigit():
#         final_answer = final_answer.replace(",", "")

#     return final_answer