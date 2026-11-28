#!/bin/bash
cd /home/minsoo3.kim/dev/CROPI

export RUN_ID=$(date +%Y%m%d_%H%M%S)_gsm8k_7b
echo "Starting GSM8K $RUN_ID" > /data1/minsoo3.kim/cropi/logs/gsm8k_7b_run.log
bash scripts/run_gsm8k_ab_7b.sh >> /data1/minsoo3.kim/cropi/logs/gsm8k_7b_run.log 2>&1

export RUN_ID=$(date +%Y%m%d_%H%M%S)_mmlu_7b
echo "Starting MMLU $RUN_ID" > /data1/minsoo3.kim/cropi/logs/mmlu_7b_run.log
bash scripts/run_mmlu_ab_7b.sh >> /data1/minsoo3.kim/cropi/logs/mmlu_7b_run.log 2>&1
