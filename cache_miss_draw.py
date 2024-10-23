import matplotlib.pyplot as plt
# Reading data from the file
file_path = 'result/cache_miss_rates.txt'

# Initialize lists for storing the data
matrix_size = []
naive_impl = []
our_impl = []
openblas_impl = []

# Read the file and extract data
with open(file_path, 'r') as file:
    for line in file:
        # Split each line by space and convert the values to float/int as appropriate
        values = line.split()
        matrix_size.append(int(values[0]))
        naive_impl.append(float(values[1]))
        our_impl.append(float(values[2]))
        openblas_impl.append(float(values[3]))

# Create a line graph
plt.figure(figsize=(10, 6))
plt.plot(matrix_size, naive_impl, label="Naive Implementation", marker='o')
plt.plot(matrix_size, our_impl, label="Our Implementation", marker='o')
plt.plot(matrix_size, openblas_impl, label="OpenBLAS Implementation", marker='o')

for i in range(len(matrix_size)):
    plt.text(matrix_size[i], naive_impl[i] + 0.5, f'{naive_impl[i]:.2f}%', ha='center', va='bottom')
    plt.text(matrix_size[i], our_impl[i] + 0.5, f'{our_impl[i]:.2f}%', ha='center', va='bottom')
    plt.text(matrix_size[i], openblas_impl[i] - 0.8, f'{openblas_impl[i]:.2f}%', ha='center', va='top')


# Adding titles and labels
plt.title("L1 Cache Miss Rate vs Matrix Size")
plt.xlabel("Matrix Size")
plt.ylabel("L1 Cache Miss Rate (%)")
plt.legend()

# Show the plot
plt.grid(True)
plt.savefig("cache-miss-rates.png")
