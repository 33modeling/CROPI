#!/bin/bash
cd /home/minsoo3.kim/dev/CROPI

echo "==========================================="
echo "Starting GSM8K Pipeline for Qwen3.5-4B"
echo "==========================================="
export RUN_ID=$(date +%Y%m%d_%H%M%S)_gsm8k_4b
echo "Run ID: $RUN_ID" > /data1/minsoo3.kim/cropi/logs/gsm8k_4b_run.log
bash scripts/run_gsm8k_ab_4b.sh >> /data1/minsoo3.kim/cropi/logs/gsm8k_4b_run.log 2>&1

echo "==========================================="
echo "Starting MMLU Pipeline for Qwen3.5-4B"
echo "==========================================="
export RUN_ID=$(date +%Y%m%d_%H%M%S)_mmlu_4b
echo "Run ID: $RUN_ID" > /data1/minsoo3.kim/cropi/logs/mmlu_4b_run.log
bash scripts/run_mmlu_ab_4b.sh >> /data1/minsoo3.kim/cropi/logs/mmlu_4b_run.log 2>&1

echo "All 4B pipelines completed."
