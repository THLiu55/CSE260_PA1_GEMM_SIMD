#!/bin/bash

# Create the result directory if it doesn't exist and clear or create the output file
mkdir -p result
> result/cache_miss_rates.txt

# Loop over specific values of n
for n in 200 400 600 800 1000 1200 1400 1600 1800 2000 2200 2400; do
    # Capture the valgrind output
    pref_out_blas=$(sudo perf stat -e L1-dcache-loads,L1-dcache-load-misses ./benchmark-blas -n 1024 2>&1)
    miss_rate_blas=$(echo "$pref_out_blas" | grep "L1-dcache-load-misses" | awk '{print $4}' | sed 's/%//')

    pref_out_blislab=$(sudo perf stat -e L1-dcache-loads,L1-dcache-load-misses ./benchmark-blislab -n 1024 2>&1)
    miss_rate_blislab=$(echo "$pref_out_blislab" | grep "L1-dcache-load-misses" | awk '{print $4}' | sed 's/%//')
    
    pref_out_naive=$(sudo perf stat -e L1-dcache-loads,L1-dcache-load-misses ./benchmark-naive -n 1024 2>&1)
    miss_rate_naive=$(echo "$pref_out_naive" | grep "L1-dcache-load-misses" | awk '{print $4}' | sed 's/%//')

    # Append the results to the output file with space-separated values
    echo "$n $miss_rate_naive $miss_rate_blislab $miss_rate_blas" >> result/cache_miss_rates.txt
done

echo "Results stored in result/cache_miss_rates.txt"