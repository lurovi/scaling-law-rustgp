#!/bin/bash

dataset=${1}	# just the dataset name without ext or anything
seedIndex=${2}	# line number of the random_seeds.txt containing the actual seed to use for execution
fset=${3}	# comma-separated names of the functions to adopt
trainSize=${4}	# number of training rows
popSize=${5}	# population size
numGen=${6}	# number of generations
configPath=${7}	# path to a config.toml file containing other arguments for the rustgp execution (e.g., cores)
runId=${8}	# Run ID to log successful runs


# === Read the actual seed from random_seeds.txt ===
actualSeed=$(sed -n "${seedIndex}p" random_seeds.txt) # seedIndex starts from 1

# Compute size = trainSize - 1
size=$((trainSize-1)) # index of the last training row to consider

# Replacing ',' with '_' in the fset string so that the resulting string can be effectively used as a directory name
functionSet=${fset//,/_}

# Select variables and target based on dataset
if [[ "$dataset" == "1595_poker" ]]; then
    variables=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24
    target=25
    validationRange=500000:999999
elif [[ "$dataset" == "1191_BNG_pbc" ]]; then
    variables=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22
    target=23
    validationRange=500000:999999
elif [[ "$dataset" == "1196_BNG_pharynx" ]]; then
    variables=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19
    target=20
    validationRange=500000:999999
elif [[ "$dataset" == "215_2dplanes" ]]; then
    variables=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28
    target=29
    validationRange=30768:40767
elif [[ "$dataset" == "344_mv" ]]; then
    variables=0,1,2,3,4,5,6,7,8,9,10,11
    target=12
    validationRange=30768:40767
elif [[ "$dataset" == "564_fried" ]]; then
    variables=0,1,2,3,4,5,6,7,8,9
    target=10
    validationRange=30768:40767
elif [[ "$dataset" == "1193_BNG_lowbwt" ]]; then
    variables=0,1,2,3,4,5,6,7,8,9,10,11,12,13
    target=14
    validationRange=21104:31103
elif [[ "$dataset" == "537_houses" ]]; then
    variables=0,1,2,3,4,5,6,7
    target=8
    validationRange=10640:20639
elif [[ "$dataset" == "1199_BNG_echoMonths" ]]; then
    variables=0,1,2,3,4,5,6,7,8
    target=9
    validationRange=7496:17495
else
    echo "Error: unknown dataset '$dataset'"
    exit 1
fi

# Ensure results and exceptions folders exist
mkdir -p results/${dataset}/${functionSet}
mkdir -p run_with_exceptions

# Build output paths
output_csv="results/${dataset}/${functionSet}/size${trainSize}_pop${popSize}_gen${numGen}_seed${seedIndex}.csv"
log_success="results/ok_${runId}.txt"
log_error="run_with_exceptions/error_${dataset}_${functionSet}_size${trainSize}_pop${popSize}_gen${numGen}_seed${seedIndex}.txt"

# Run the GP experiment
target/release/rustgp \
    --config ${configPath} \
    --cache-size 250000 \
    --generation-logging-step 500 \
    --no-progress \
    --output-type empty \
    --header \
    --dataset datasets/${dataset}_train_seed${seedIndex}.csv \
    --variables ${variables} \
    --target ${target} \
    --range 0:${size} \
    --validation ${validationRange} \
    --simplify \
    --depth-wise-sampling \
    --init-min-depth 1 \
    --init-max-depth 4 \
    --max-depth 6 \
    --fset ${fset} \
    --fitness mse \
    --pop ${popSize} \
    --generations ${numGen} \
    --seed ${actualSeed} \
    --csv-output ${output_csv} \
    --csv-metrics population_size,best_fitness,training_fitness,validation_fitness,diversity,generation_time,cache_hit_ratio,best_individual \
    --val-metrics mse,mae,rsquared 2> "${log_error}"

# Check if run succeeded
if [[ $? -eq 0 ]]; then
    echo "${dataset};${seedIndex};${fset};${trainSize};${popSize};${numGen};${configPath};${runId}" >> "${log_success}"
    rm -f "${log_error}" # remove error log if it was created but run succeeded
    echo "Run successful ✅"
else
    echo "Run failed ❌, details in ${log_error}"
fi

