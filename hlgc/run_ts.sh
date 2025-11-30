#!/bin/bash
# This script is used to run movel validation for all datasets
# with set transformer pooling

# Set the environment
cd /home/paolo/HLGC || exit
conda deactivate
source .venv/bin/activate
export PYTHONPATH=/home/frazzetp/HLGC/hlgc:$PYTHONPATH
export FORCE_CUDA=1

cd /home/paolo/HLGC/hlgc || exit

# Set the datasets
datasets=("DD" "NCI1" "IMDB-BINARY" "IMDB-MULTI" "PROTEINS")

# Line Graph = 2
echo "Running Line Graph = 2 on GPU 0"
line_graphs=2
for dataset in "${datasets[@]}"
do
    CUDA_VISIBLE_DEVICES=0 python main_hfflg.py --config ./config/config_hfflg_ts.yaml \
    --exp_name "${dataset}_${line_graphs}_v2_ts" \
    --data.dataset "$dataset" --model.num_line_graphs "$line_graphs" \
    --model.weight_sharing False > ../run_ts_logs/"${dataset}_${line_graphs}_v2_ts".log 2>&1 &
    echo "Running Line Graph = 2 on GPU 0 for dataset $dataset"
    sleep 1m
done

# Line Graph = 3
echo "Running Line Graph = 3 on GPU 1"
line_graphs=3
for dataset in "${datasets[@]}"
do
    CUDA_VISIBLE_DEVICES=1 python main_hfflg.py --config ./config/config_hfflg_ts.yaml \
    --exp_name "${dataset}_${line_graphs}_v2_ts" \
    --data.dataset "$dataset" --model.num_line_graphs "$line_graphs" \
    --model.weight_sharing False > ../run_ts_logs/"${dataset}_${line_graphs}_v2_ts".log 2>&1 &
    echo "Running Line Graph = 3 on GPU 1 for dataset $dataset"
    sleep 1m
done

# Wait for all processes to finish
wait
echo "All processes finished"
