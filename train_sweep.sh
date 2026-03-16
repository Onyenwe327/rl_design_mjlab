#!/bin/bash
#   bash train_sweep.sh
#   nohup bash train_sweep.sh > sweep.log 2>&1 &

TIMESTEPS=50000000
NUM_ENVS=2048
EVAL_EPISODES=10

for L in 0.1 0.2 0.4; do
    echo "============================================"
    echo "  Training L=${L}m"
    echo "============================================"
    python train_mjlab.py \
        --link_length    $L \
        --num_envs       $NUM_ENVS \
        --timesteps      $TIMESTEPS \
        --eval_episodes  $EVAL_EPISODES
    echo "  Done L=${L}m"
    echo ""
done

echo "All done! Results summary:"
echo "---------------------------------------"
for L in 0.100 0.200 0.400; do
    LATEST=$(ls -d runs_mjlab/artifacts/L${L}_* 2>/dev/null | sort | tail -1)
    if [ -n "$LATEST" ]; then
        python3 -c "
import json
d = json.load(open('$LATEST/metadata.json'))   # score is in metadata.json
s = d.get('eval_stats', {})
print(f\"  L=${L}:  score={d.get('score',0):.1f}  n={s.get('n_samples','?')}  std={s.get('std',0):.1f}  median={s.get('median',0):.1f}  [{s.get('min',0):.1f}, {s.get('max',0):.1f}]\")
" 2>/dev/null || echo "  L=${L}:  metadata.json not found"
    else
        echo "  L=${L}:  no artifact found"
    fi
done