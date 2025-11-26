#!/usr/bin/env bash
set -e

CONFIG="cosense/configs/base_config.yaml"
EXP_NAME="toy_ctc"

python -m cosense.training.train_cosense \
  --config ${CONFIG} \
  --experiment_name ${EXP_NAME}

CKPT="runs/${EXP_NAME}/cosense_agent.pt"
RESULT_DIR="runs/${EXP_NAME}/ctc"

mkdir -p ${RESULT_DIR}

for R in 1.0 0.75 0.5 0.25
do
  python -m cosense.training.eval_cosense \
    --config ${CONFIG} \
    --checkpoint ${CKPT} \
    --results_path ${RESULT_DIR}/eval_token_${R}.json \
    --token_ratio ${R}
done

python -m cosense.analysis.plot_ctc \
  --results_dir ${RESULT_DIR}
