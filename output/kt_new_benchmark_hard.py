from tqdm import tqdm
import sys
import re
import json
import os
from typing import List
import pandas as pd

def get_file_paths(dir_path: str) -> List[str]:
    # 특정 키워드 포함된 jsonl 파일만 필터링
    pattern = r"^(?=.*(k_honorifics|k_implicature|k_lexicon|k_referential|ko_comprehensivegen)).+\.jsonl$"
    
    # 원하는 파일만 추출
    files_with_keyword = [file for file in os.listdir(dir_path) if re.search(pattern, file)]

    # "_hard" 파일 제외
    files_to_convert = list(filter(lambda file: "_hard" not in file, files_with_keyword))

    if len(files_to_convert) == 0:
        print("❌ 변환할 파일이 없습니다.")
        print("프로그램 종료")
        sys.exit()

    return [os.path.join(dir_path, file) for file in files_to_convert]

def get_task_name(file_path: str) -> str:
    """파일 경로에서 task 명 추출"""
    file_name = file_path.split('/')[-1]
    match = re.search(r"samples_(k_honorifics|k_implicature|k_lexicon|k_referential|ko_comprehensivegen)_\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}\.\d+\.jsonl$", file_name)
    if not match:
        raise ValueError(f"⚠️ 파일명에서 task_name을 추출할 수 없음: {file_name}")
    return match[1]

def get_hard_id(task_name: str) -> List[str]:
    """task_name에 맞는 hard id 추출"""
    # id를 불러올 파일 경로
    tasks_paths = {
        "k_honorifics":"../lm_eval/tasks/kt_new_benchmarks/data/k_honorifics_hard.jsonl",
        "k_implicature": "../lm_eval/tasks/kt_new_benchmarks/data/k_implicature_hard.jsonl",
        "k_lexicon": "../lm_eval/tasks/kt_new_benchmarks/data/k_lexicon_hard.jsonl",
        "k_referential": "../lm_eval/tasks/kt_new_benchmarks/data/k_referential_hard.jsonl",
        "ko_comprehensivegen": "../lm_eval/tasks/kt_new_benchmarks/data/ko_comprehensivegen_hard.jsonl",}
    if task_name not in tasks_paths:
        raise KeyError(f"⚠️ task_name '{task_name}'이(가) tasks_paths에 없음")
    
    hard_data_path = tasks_paths[task_name] # 경로 추출
    if not os.path.exists(hard_data_path):
        raise FileNotFoundError(f"⚠️ hard 데이터 파일이 존재하지 않음: {hard_data_path}")

    data_list = []
    with open(hard_data_path, "r", encoding="utf-8") as f:
        for line in f:
            data_list.append(json.loads(line))
    
    return [data['id'] for data in data_list]

def filter_hard_questions(file_path, hard_id):
    """
    input filed에서 hard_id 추출하여 output log 저장, 결과 출력 및 저장
    
    Args:
        file_path (str): 
            input json file의 경로
        hard_id (List[str]): 
            hard_id 리스트

    Returns: None
    """
    def save_output(file_path, output):
        """output jsonl 포맷으로 저장"""
        # save output
        # 정규식 패턴
        pattern = r"(k_honorifics|k_implicature|k_lexicon|k_referential|ko_comprehensivegen)"
        
        # input path에 파일명만 수정해서 output path 생성
        output_path = re.sub(pattern, r"\1_hard", file_path)

        with open(output_path, "w", encoding="utf-8") as f:
            for line in output:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")

        print("✅ JSONL 파일 저장 완료!")
        print(f"저장된 파일: {output_path}")
        return output_path
    
    def compute_output(output, output_path) -> str:
        """결과 계산 및 저장"""
        try: 
            result = []
            for doc in output: 
                result.append(doc["exact_match"])
            total = sum(result)
            average = total / len(output)
            print(f"🧮 계산된 hard 결과")
            print(f"question_num: {len(output)}, Total: {total}, Average: {average}")
        except: 
            print("❌ 계산 중 오류 발생")
        
        try: 
            # 결과 저장
            output_path = output_path.replace(".jsonl", "_result.txt")
            hard_result_text = f"question_num: {len(output)}, Total: {total}, Average: {average}"
            with open(output_path, "w") as f:
                f.write(hard_result_text)
            print(f"저장된 경로: {output_path}")
        except: 
            print("❌ 결과 저장 중 오류 발생")
        return 
 
    # input 파일 읽기
    input = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                doc = json.loads(line.strip())
                input.append(doc)
            except json.JSONDecodeError as e:
                print(f"⚠️ JSON 디코딩 오류 발생: {e}")
                print(f"📌 문제가 발생한 파일: {file_path}")
                return
    # hard_id에 해당하는 데이터만 추출
    output = [data for data in input if data['doc']['id'] in hard_id]    
    
    if len(output) == 0:
        print("❌ hard_version으로 추출된 데이터가 없습니다.")
        return
    output_path = save_output(file_path, output) # 결과 저장
    compute_output(output, output_path) # 결과 계산 및 저장
    return 
    
def __main__(dir_path):
    # 변경할 파일 경로 리스트 추출
    input_file_paths = get_file_paths(dir_path)
    print(f"변환할 파일 목록: {input_file_paths}")

    # for file_path in input_file_paths:
    conversion_fail = 0
    for file_path in tqdm(input_file_paths, desc=f"filtering hard questions"):
        try: 
            task_name = get_task_name(file_path)
            hard_id = get_hard_id(task_name)
            filter_hard_questions(file_path, hard_id)
        except Exception as e: 
            print(f"❌ {file_path} 변환 중 오류 발생")
            print(f"📌 오류 메시지: {e}")  # 오류 메시지 출력
            conversion_fail += 1
            continue

    target_num = len(input_file_paths)
    print(f"{target_num}개 중에 {conversion_fail}개 실패, {target_num-conversion_fail} 변환 성공")

if __name__ == "__main__":
    dir_paths = [
        "Midm-base-chat"
        ]
    
    for dir_path in dir_paths:
        print(f"📂 {dir_path} 디렉토리 변환 시작")
        __main__(dir_path)