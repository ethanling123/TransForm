#!/bin/bash
# Download the conversations of MCPMark's published runs (Hugging Face dataset Jakumetsu/mcpmark-trajectory-log, MIT) for
# the given models: messages.json and meta.json of every task on the five servers, about 30 MB per model and run.
#   benchmarks/scripts/fetch_mcpmark_runs.sh claude-sonnet-4 gpt-5-high
#   RUN=run-2 benchmarks/scripts/fetch_mcpmark_runs.sh claude-sonnet-4
cd "$(dirname "$0")/../.." || exit 1
mkdir -p results/mcpmark/trajectories && cd results/mcpmark/trajectories || exit 1
HUB=https://huggingface.co
DATASET=datasets/Jakumetsu/mcpmark-trajectory-log
for model in "$@"; do
  for service in postgres filesystem playwright github notion; do
    curl -s "$HUB/api/$DATASET/tree/main/mcpmark-v1-0905/${model}__${service}/${RUN:-run-1}?recursive=true&limit=1000" \
      | python3 -I -c "import json,sys; [print(x['path']) for x in json.load(sys.stdin) if x['type']=='file' and x['path'].endswith(('messages.json','meta.json'))]" \
      | while read -r path; do
          [ -s "$path" ] && continue
          mkdir -p "$(dirname "$path")"
          curl -sfL --retry 3 -o "$path" "$HUB/$DATASET/resolve/main/$path" || echo "FAILED $path"
        done
  done
  echo "$model: $(find "mcpmark-v1-0905" -path "*/${model}__*/${RUN:-run-1}/*/messages.json" | wc -l | tr -d ' ') conversations"
done
