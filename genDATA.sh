#!/bin/bash
#Generate data.txt
#May need to set execute permission: "chmod +x genDATA.sh"
matrix_sizes=(512 513 768 769 1023 1024 1025 1033 2047 2048 2049)


> data.txt

AVG_SUM=0
for size in "${matrix_sizes[@]}"
do
	printf 'Testing N=%d\t' $size
	SUM=0
	for i in {1..20}
	do
		OUTPUT=$(./benchmark-blislab -n $size -g)
		GFLOPS=$(echo $OUTPUT | awk '{print $2}')
		SUM=$(awk '{print $1+$2}' <<<"${SUM} ${GFLOPS}")
	done
	AVG=$(awk '{print $1/20}' <<<"${SUM}")
	AVG_SUM=$(awk '{print $1+$2}' <<<"${AVG_SUM} ${AVG}")
	printf 'AVG %s GFLOPS\n'  $AVG 
	printf '%d\t%s\n' $size $AVG >> data.txt
done
printf 'AVG %s GFLOPS\n' $(awk '{print $1/11}' <<<"${AVG_SUM}")


printf 'Results saved in data.txt\n'