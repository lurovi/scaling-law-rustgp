#!/bin/bash

# Arguments
TARGET_PATH="$1"      # e.g., temp/foo/bar
GROUP_NAME="$2"       # e.g., group

# Check args
if [[ -z "$TARGET_PATH" || -z "$GROUP_NAME" ]]; then
    echo "Usage: $0 <path> <group>"
    exit 1
fi

# Create the directory (including parent folders)
mkdir -p "$TARGET_PATH"

# Change group ownership recursively
chgrp -R "$GROUP_NAME" "$TARGET_PATH"

# Set permissions: group read/write/execute
chmod -R g+rwX "$TARGET_PATH"

# Apply setgid so new files inherit group
find "$TARGET_PATH" -type d -exec chmod g+s {} +

echo "Group '$GROUP_NAME' assigned to '$TARGET_PATH' with inherited permissions."

