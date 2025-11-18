#!/bin/bash

# Usage message
usage() {
    echo "Usage: $0 [--unique] <file1.txt> <file2.txt>"
    echo "  --unique    Compare files ignoring duplicate lines (set comparison)"
    exit 1
}

# Parse arguments
unique_mode=false
if [ "$1" = "--unique" ]; then
    unique_mode=true
    shift
fi

if [ "$#" -ne 2 ]; then
    usage
fi

file1="$1"
file2="$2"

# Security checks
if [ ! -f "$file1" ]; then
    echo "Error: '$file1' does not exist or is not a file."
    exit 1
fi

if [ ! -f "$file2" ]; then
    echo "Error: '$file2' does not exist or is not a file."
    exit 1
fi

# Normalize: remove empty lines and sort
cleaned1=$(grep -v '^[[:space:]]*$' "$file1")
cleaned2=$(grep -v '^[[:space:]]*$' "$file2")

if $unique_mode; then
    # Remove duplicates for set-based comparison
    cleaned1=$(echo "$cleaned1" | sort | uniq)
    cleaned2=$(echo "$cleaned2" | sort | uniq)
else
    # Full comparison (duplicates matter)
    cleaned1=$(echo "$cleaned1" | sort)
    cleaned2=$(echo "$cleaned2" | sort)
fi

# Use `comm` to check for differences
if comm -3 <(echo "$cleaned1") <(echo "$cleaned2") | grep -q .; then
    echo "The files have different content."
else
    echo "The files have the same content."
fi

