#!/bin/sh

# Check arguments
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <input_file> <output_file>"
    exit 1
fi

input="$1"
output="$2"

# Validate input file
if [ ! -f "$input" ]; then
    echo "Error: '$input' does not exist or is not a file."
    exit 1
fi

# Create sorted unique file
grep -v '^[[:space:]]*$' "$input" | sort | uniq > "$output"

