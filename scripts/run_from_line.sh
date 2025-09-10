#!/bin/bash

# Usage:
#   ./run_from_line.sh line_number combinations.txt
#   ./run_from_line.sh start_line end_line combinations.txt

run_line() {
    line_number=$1
    input_file=$2

    line=$(sed -n "${line_number}p" "$input_file")

    if [[ -z "$line" ]]; then
        echo "Warning: line $line_number not found in $input_file"
        return
    fi

    # Split the line by ';' into variables
    IFS=';' read -r dataset seedIndex fset trainSize popSize numGen cores runId <<< "$line"

    echo ">>> Running line $line_number: $dataset;$seedIndex;$fset;$trainSize;$popSize;$numGen;$cores;$runId"
    ./scripts/run_rustgp.sh "$dataset" "$seedIndex" "$fset" "$trainSize" "$popSize" "$numGen" "$cores" "$runId"
}

if [[ $# -eq 2 ]]; then
    # Single line mode
    line_number=$1
    input_file=$2
    run_line "$line_number" "$input_file"
elif [[ $# -eq 3 ]]; then
    # Range mode
    start_line=$1
    end_line=$2
    input_file=$3

    for ((i=start_line; i<=end_line; i++)); do
        run_line "$i" "$input_file"
    done
else
    echo "Usage:"
    echo "  $0 line_number combinations.txt"
    echo "  $0 start_line end_line combinations.txt"
    exit 1
fi

