#!/usr/bin/env bash
# Industrial SOTA push: build V2 cache, then eval dp_rerank at top-30/50/70
# with mem0 QA + mem0 lenient judge. Fully separate from the paper baseline.
set -euo pipefail
cd "$(dirname "$0")"
: "${GEMINI_API_KEY:?set GEMINI_API_KEY}"
: "${DASHSCOPE_API_KEY:?set DASHSCOPE_API_KEY}"
mkdir -p logs
echo "===== build cache_v2 ($(date +%H:%M:%S)) ====="
python build_cache_v2.py 2>&1 | tee logs/build_cache_v2.log
for k in 30 50 70; do
  echo "===== eval sota_dp_rerank_${k} ($(date +%H:%M:%S)) ====="
  python eval_sota.py "sota_dp_rerank_${k}" "${k}" 2>&1 | tee "logs/sota_dp_rerank_${k}.log"
done
echo "===== ALL SOTA DONE ====="
cat results_sota.tsv
