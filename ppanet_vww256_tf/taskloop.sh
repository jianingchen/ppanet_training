#!/bin/bash

# Usage: ./taskloop.sh <start> <end>
# Example: ./taskloop.sh 1 10

script=$1
start=$2
end=$3

for ((i=start; i<=end; i++)); do
    echo "|"
    echo "|"
    echo "|"
    echo "| Task Loop: $i"
    echo "|"
    echo "|"
    echo "|"
    python "$script" "$i"
done