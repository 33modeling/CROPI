#!/bin/bash
cd /home/minsoo3.kim/dev/CROPI
export RUN_ID=20260716_100000_final

bash scripts/run_gsm8k_ab_ds1_5b.sh > /data1/minsoo3.kim/cropi/logs/gsm8k_final.log 2>&1
bash scripts/run_mmlu_ab_ds1_5b.sh > /data1/minsoo3.kim/cropi/logs/mmlu_final.log 2>&1
