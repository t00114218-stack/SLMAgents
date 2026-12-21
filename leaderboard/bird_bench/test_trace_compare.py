#!/usr/bin/env python3
import json
import re

# Compare queries from Pass 4 (72% EX) vs Pass 5 (64% EX)
with open('leaderboard/bird_bench/output/predict_dev_detailed.jsonl') as f:
    records = [json.loads(line) for line in f if line.strip()]

print(f"Loaded {len(records)} records from latest run:")
ex_count = sum(1 for r in records if r.get('is_ex'))
valid_count = sum(1 for r in records if r.get('is_valid'))
print(f"EX: {ex_count}/{len(records)} ({ex_count/len(records)*100:.1f}%) | Valid: {valid_count}/{len(records)} ({valid_count/len(records)*100:.1f}%)")
