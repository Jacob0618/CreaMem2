#!/usr/bin/env bash
# Image-enhanced SOTA run: gemini-2.5-pro image reading -> V2 cache_v2_img -> dp_rerank 20/30
# -> mem0 QA -> gemini-3 judge + 4o-mini judge. Separate data store from cache_v2.
set -euo pipefail
cd "$(dirname "$0")"
: "${GEMINI_API_KEY:?}"; : "${DASHSCOPE_API_KEY:?}"; : "${OPENROUTER_API_KEY:?}"
mkdir -p logs
export SOTA_CACHE=cache_v2_img

echo "===== build cache_v2_img ($(date +%H:%M:%S)) ====="
python build_cache_v2_img.py 2>&1 | tee logs/build_cache_v2_img.log

for k in 20 30; do
  echo "===== eval sota_img_dp_rerank_${k} ($(date +%H:%M:%S)) ====="
  python eval_sota.py "sota_img_dp_rerank_${k}" "${k}" 2>&1 | tee "logs/sota_img_dp_rerank_${k}.log"
done

echo "===== 4o-mini rejudge ($(date +%H:%M:%S)) ====="
python rejudge_4omini.py sota_img_dp_rerank_20 sota_img_dp_rerank_30 2>&1 | tee logs/rejudge_img_4omini.log

echo "===== ALL IMG DONE ====="
echo "--- gemini judge ---"; grep sota_img results_sota.tsv
echo "--- 4o-mini judge ---"; grep sota_img results_sota_4omini.tsv
