#!/bin/bash

# Usage:
#   ./split_file_equally.sh input.txt N [output_dir] [--force]
# Splits input.txt into chunks of N lines:
#   output_dir/input_1.txt, output_dir/input_2.txt, ...

input_file=$1
lines_per_file=$2
output_dir=$3
force_flag=$4

if [[ -z "$input_file" || -z "$lines_per_file" ]]; then
    echo "Usage: $0 input_file N [output_dir] [--force]"
    exit 1
fi

if [[ ! -f "$input_file" ]]; then
    echo "Error: file '$input_file' not found"
    exit 1
fi

# Default output dir = current directory
if [[ -z "$output_dir" || "$output_dir" == "--force" ]]; then
    output_dir="."
fi

mkdir -p "$output_dir"

# Get filename parts
filename=$(basename -- "$input_file")
extension="${filename##*.}"
basename="${filename%.*}"

# Check for existing chunk files unless --force is set
if [[ "$force_flag" != "--force" ]]; then
    existing=$(ls "${output_dir}/${basename}_"*".${extension}" 2>/dev/null | wc -l)
    if [[ $existing -gt 0 ]]; then
        echo "Error: Found existing files like ${basename}_*.${extension} in $output_dir."
        echo "       Use --force to overwrite."
        exit 1
    fi
fi

# Split into temporary files
split -d -l "$lines_per_file" "$input_file" "${output_dir}/tmp_split_"

# Rename chunks to basename_1.extension, basename_2.extension, ...
counter=1
for f in "${output_dir}"/tmp_split_*; do
    mv -f "$f" "${output_dir}/${basename}_${counter}.${extension}"
    ((counter++))
done

echo "✅ Split completed into $((counter-1)) files in $output_dir"

