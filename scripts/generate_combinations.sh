#!/bin/bash

# Usage: ./generate_combinations.sh config.json 8
json_file=$1   # path to JSON config file
config_toml_file=$2    # path to the config.toml file containing additional parameters for the rustgp execution (e.g., cores)

# Output file = same as json file but with .txt extension
output_file="${json_file%.json}.txt"
filename=$(basename -- "$output_file")
runId="${filename%.*}"

# Ensure jq is installed
if ! command -v jq &>/dev/null; then
    echo "Error: jq is required but not installed."
    exit 1
fi

# Read arrays from JSON
datasets=($(jq -r '.dataset[]' "$json_file"))
seedIndexes=($(jq -r '.seedIndex[]' "$json_file"))
fsets=($(jq -r '.fset[]' "$json_file"))
trainSizes=($(jq -r '.trainSize[]' "$json_file"))
popSizes=($(jq -r '.popSize[]' "$json_file"))
numGens=($(jq -r '.numGen[]' "$json_file"))

# Check if the files exist
if [ -f "$output_file" ]; then
    echo "Output file already exists."
    exit 1
fi

# Create the output file
> "$output_file"

# Generate Cartesian product
for dataset in "${datasets[@]}"; do
  for seedIndex in "${seedIndexes[@]}"; do
    for fset in "${fsets[@]}"; do
      for trainSize in "${trainSizes[@]}"; do
        for popSize in "${popSizes[@]}"; do
          for numGen in "${numGens[@]}"; do
            echo "${dataset};${seedIndex};${fset};${trainSize};${popSize};${numGen};${config_toml_file};${runId}" >> "$output_file"
          done
        done
      done
    done
  done
done

echo "Generated combinations saved to $output_file"

