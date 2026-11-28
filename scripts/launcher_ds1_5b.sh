#!/bin/bash
cd /home/minsoo3.kim/dev/CROPI

echo "==========================================="
echo "Starting GSM8K Pipeline for DeepSeek 1.5B"
echo "==========================================="
export RUN_ID=$(date +%Y%m%d_%H%M%S)_gsm8k_ds1_5b
echo "Run ID: $RUN_ID" > /data1/minsoo3.kim/cropi/logs/gsm8k_ds1_5b_run.log
bash scripts/run_gsm8k_ab_ds1_5b.sh >> /data1/minsoo3.kim/cropi/logs/gsm8k_ds1_5b_run.log 2>&1

echo "==========================================="
echo "Starting MMLU Pipeline for DeepSeek 1.5B"
echo "==========================================="
export RUN_ID=$(date +%Y%m%d_%H%M%S)_mmlu_ds1_5b
echo "Run ID: $RUN_ID" > /data1/minsoo3.kim/cropi/logs/mmlu_ds1_5b_run.log
bash scripts/run_mmlu_ab_ds1_5b.sh >> /data1/minsoo3.kim/cropi/logs/mmlu_ds1_5b_run.log 2>&1

echo "All DeepSeek 1.5B pipelines completed."
