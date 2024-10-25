#!/bin/bash

KC=(64)
MC=(64)
NC=(64)

# Generate powers of two for MR and NR
powers_of_two() {
    local max_value=$1
    local value=4
    while [ "$value" -le "$max_value" ]; do
        echo "$value"
        value=$((value * 2))
    done
}

# Nested loops
for kc in "${KC[@]}"
do
    for mc in "${MC[@]}"
    do
        for nc in "${NC[@]}"
        do
            # Iterate over MR values which are powers of two and MR < MC
            for mr in $(powers_of_two $mc)
            do
                # Iterate over NR values which are powers of two and NR < NC
                for nr in $(powers_of_two $nc)
                do
                    echo "KC=$kc, MC=$mc, NC=$nc, MR=$mr, NR=$nr"
                    ./cache_analyse2.sh $kc $mc $nc $mr $nr
                done
            done
        done
    done
done