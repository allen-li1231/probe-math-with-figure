#!/bin/bash
# Login-node watcher (sleep/squeue only, no compute). Waits for the A100 allocation to
# start, then runs run_pilot.sh inside it as an overlapping step.
#   nohup bash slurm/watch_and_launch.sh 24415014 > logs/watch.log 2>&1 &
JOB=${1:?job id}
ROOT=${ROOT:-$HOME/scratch/geo-vlm-probing}
cd "$ROOT"; mkdir -p logs
while true; do
  st=$(squeue -j "$JOB" -h -o %T 2>/dev/null)
  echo "$(date '+%F %T') job $JOB state=${st:-GONE}"
  if [ "$st" = RUNNING ]; then break; fi
  if [ -z "$st" ]; then echo "job $JOB no longer in queue"; exit 1; fi
  sleep 300
done
sleep 60   # let the allocation settle
# does a plain overlapping step see the GPUs? if not, request one explicitly
if srun --jobid="$JOB" --overlap -n1 -N1 nvidia-smi -L 2>&1 | tee logs/step_gpu_check.txt | grep -q "GPU 0"; then
  GRES=()
else
  echo "plain step sees no GPU; retrying with --gres=gpu:a100:1"
  GRES=(--gres=gpu:a100:1)
fi
echo "$(date '+%F %T') launching pilot (gres: ${GRES[*]:-inherit})"
srun --jobid="$JOB" --overlap -n1 -N1 "${GRES[@]}" bash slurm/zaratan/run_pilot.sh > logs/pilot.log 2>&1
echo "$(date '+%F %T') pilot exited rc=$?"
