#!/bin/bash

# Task와 Model 리스트 정의
# tasks=("kobest" "gsm8k" "ko_winogrande" "winogrande" "leaderboard_ifeval" "leaderboard_math_hard" "leaderboard_gpqa" "leaderboard_musr" "mmlu_pro" "leaderboard_bbh")
tasks=("kobest" "gsm8k" "ko_winogrande" "leaderboard_math_hard")

# models=("Midm-bitext-S-Chat-v2.1.0" "Llama-3.1-kt-Chat-74B-1.0c" "Llama-3.1-kt-Chat-74B-2.0c" "Llama3.1-70B-Instruct" "EXAONE-3.5-32B-Instruct" "EXAONE-3.5-7.8B-Instruct")
models=("Llama3.1-70B-Instruct" "EXAONE-3.5-32B-Instruct")

# Model에 따른 Hugging Face 모델 경로 매핑
declare -A model_paths
model_paths["Midm-bitext-S-Chat-v2.1.0"]="/vfroot/n22-largeai/studio/Midm-bitext-S-Chat/midm-bitext-s-chat-210"
model_paths["Llama-3.1-kt-Chat-74B-1.0c"]="/vfroot/n22-model/hub/llama3_1_74B-kt-v1_0c"
model_paths["Llama-3.1-kt-Chat-74B-2.0c"]="/vfroot/n22-model/hub/llama3_1_74B-kt-v2_0c"
model_paths["Llama3.1-70B-Instruct"]="meta-llama/Llama-3.1-70B-Instruct"
model_paths["EXAONE-3.5-32B-Instruct"]="LGAI-EXAONE/EXAONE-3.5-32B-Instruct"
model_paths["EXAONE-3.5-7.8B-Instruct"]="LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct"

# CUDA 디바이스 설정
<<<<<<< HEAD:sh_scripts/run_lm_eval2.sh
nvidia-smi
export CUDA_VISIBLE_DEVICES=3,4
=======
export CUDA_VISIBLE_DEVICES=4,5,6,7
>>>>>>> f06f19ad (250113):sh_scripts/deprecated/run2.sh

# 출력 디렉토리 설정
output_dir="output"
log_dir="logs"

# logs 디렉토리 생성
mkdir -p $log_dir

# 실행
for model in "${models[@]}"; do
    for task in "${tasks[@]}"; do
        echo "Running task: $task on model: $model"

        # 기본 명령어 생성
        cmd="lm_eval --model hf \
            --model_args pretrained=${model_paths[$model]},parallelize=True"

        # trust_remote_code=True는 exaone 모델일 때만 추가
        if [[ "$model" == "EXAONE-3.5-32B-Instruct" || "$model" == "EXAONE-3.5-7.8B-Instruct" ]]; then
            cmd+=",trust_remote_code=True"
        fi

        # Task-specific --num_fewshot 옵션 추가
        if [[ "$task" == "leaderboard_math_hard" ]]; then
            cmd+=" --num_fewshot 4"
        elif [[ "$task" == "mmlu_pro" || "$task" == "winogrande" || "$task" == "gsm8k" || "$task" == "ko_winogrande" ]]; then
            cmd+=" --num_fewshot 5"
        elif [[ "$task" == "leaderboard_bbh" ]]; then
            cmd+=" --num_fewshot 3"
        fi

        # 나머지 옵션 추가
        cmd+=" --tasks $task \
            --batch_size auto \
            --output_path $output_dir/${model}_${task}_output.json \
            --log_samples"

        # 동기적으로 실행
        bash -c "$cmd" > $log_dir/${model}_${task}_output.log 2>&1
        echo "Task $task on model $model has completed. Logs: $log_dir/${model}_${task}_output.log"
    done
done

echo "All tasks have been completed!"
