#!/bin/bash

# Usage:
#   ./run_from_line.sh line_number combinations.txt
#   ./run_from_line.sh start_line end_line combinations.txt
#   ./run_from_line.sh start_line end_line combinations.txt --parallel N

run_line() {
    line_number=$1
    input_file=$2

    line=$(sed -n "${line_number}p" "$input_file")

    if [[ -z "$line" ]]; then
        echo "Warning: line $line_number not found in $input_file"
        return
    fi

    # Split the line by ';' into variables
    IFS=';' read -r dataset seedIndex fset trainSize popSize numGen configPath runId <<< "$line"

    echo ">>> Running line $line_number: $dataset;$seedIndex;$fset;$trainSize;$popSize;$numGen;$configPath;$runId"
    ./scripts/run_rustgp.sh "$dataset" "$seedIndex" "$fset" "$trainSize" "$popSize" "$numGen" "$configPath" "$runId"
}

if [[ $# -eq 2 ]]; then
    # Single line mode
    line_number=$1
    input_file=$2
    run_line "$line_number" "$input_file"
elif [[ $# -eq 3 ]]; then
    # Range mode, sequential execution
    start_line=$1
    end_line=$2
    input_file=$3

    for ((i=start_line; i<=end_line; i++)); do
        run_line "$i" "$input_file"
    done
elif [[ $# -eq 5 && $4 == "--parallel" ]]; then
    # Range mode with parallel execution
    start_line=$1
    end_line=$2
    input_file=$3
    jobs=$5

    export -f run_line
    export input_file

    seq "$start_line" "$end_line" | parallel -j "$jobs" run_line {} "$input_file"
else
    echo "Usage:"
    echo "  $0 line_number combinations.txt"
    echo "  $0 start_line end_line combinations.txt"
    echo "  $0 start_line end_line combinations.txt --parallel N"
    exit 1
fi

