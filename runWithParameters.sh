#!/bin/bash

mkdir -p result
>> result/fineTune.txt

matrix_sizes=(512 513 768 769 1023 1024 1025 1033 2047 2048 2049)

# execute make without print to console
make clean
make -s DGEMM_KC=$1 DGEMM_MC=$2 DGEMM_NC=$3 DGEMM_MR=$4 DGEMM_NR=$5

for size in "${matrix_sizes[@]}"
do
	printf 'Testing N=%d' $size
	SUM=0
	for i in {1..5}
	do
		OUTPUT=$(./benchmark-blislab -n $size -g)
		GFLOPS=$(echo $OUTPUT | awk '{print $2}')
		SUM=$(awk '{print $1+$2}' <<<"${SUM} ${GFLOPS}")
	done
	AVG=$(awk '{print $1/5}' <<<"${SUM}")
	AVG_SUM=$(awk '{print $1+$2}' <<<"${AVG_SUM} ${AVG}")
done
AVG_SUM=$(awk '{print $1/11}' <<<"${AVG_SUM}")
printf '\nAVG %s GFLOPS\n'  $AVG_SUM
printf '%d\t%d\t%s\n' $4 $5 $AVG >> result/fineTune.txt
