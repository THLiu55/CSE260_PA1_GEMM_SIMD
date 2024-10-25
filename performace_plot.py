import matplotlib.pyplot as plt

# Initialize lists for storing the data
matrix_size = []
naive_impl = []
naive_outer_impl = []
sve_1reg = []
sve_2reg = []
sve_4reg = []
sve_8reg = []
sve_4x4reg = []
sve_4x8reg = []
sve_4x12reg = []
sve_4x16reg = []
blas = []
hybrid = []

# Read the file and extract data
with open('result/naive_inner.txt', 'r') as file:
    for line in file:
        # Split each line by space and convert the values to float/int as appropriate
        values = line.split()
        matrix_size.append(int(values[0]))
        naive_impl.append(float(values[1]))

with open('result/naive_outer.txt', 'r') as file:
    for line in file:
        # Split each line by space and convert the values to float/int as appropriate
        values = line.split()
        naive_outer_impl.append(float(values[1]))

with open('result/sve_1reg.txt', 'r') as file:
    for line in file:
        # Split each line by space and convert the values to float/int as appropriate
        values = line.split()
        sve_1reg.append(float(values[1]))

with open('result/sve_2reg.txt', 'r') as file:
    for line in file:
        # Split each line by space and convert the values to float/int as appropriate
        values = line.split()
        sve_2reg.append(float(values[1]))

with open('result/sve_4reg.txt', 'r') as file:
    for line in file:
        # Split each line by space and convert the values to float/int as appropriate
        values = line.split()
        sve_4reg.append(float(values[1]))

with open('result/sve_8reg.txt', 'r') as file:
    for line in file:
        # Split each line by space and convert the values to float/int as appropriate
        values = line.split()
        sve_8reg.append(float(values[1]))

with open('result/sve_4x4reg.txt', 'r') as file:
    for line in file:
        # Split each line by space and convert the values to float/int as appropriate
        values = line.split()
        sve_4x4reg.append(float(values[1]))

with open('result/sve_4x8reg.txt', 'r') as file:
    for line in file:
        # Split each line by space and convert the values to float/int as appropriate
        values = line.split()
        sve_4x8reg.append(float(values[1]))

with open('result/sve_4x12reg.txt', 'r') as file:
    for line in file:
        # Split each line by space and convert the values to float/int as appropriate
        values = line.split()
        sve_4x12reg.append(float(values[1]))

with open('result/sve_4x16reg.txt', 'r') as file:
    for line in file:
        # Split each line by space and convert the values to float/int as appropriate
        values = line.split()
        sve_4x16reg.append(float(values[1]))

with open('result/blas.txt', 'r') as file:
    for line in file:
        # Split each line by space and convert the values to float/int as appropriate
        values = line.split()
        blas.append(float(values[1]))

with open('result/hybrid.txt', 'r') as file:
    for line in file:
        # Split each line by space and convert the values to float/int as appropriate
        values = line.split()
        hybrid.append(float(values[1]))

# Create a line graph
plt.figure(figsize=(10, 6))
plt.plot(matrix_size, naive_outer_impl, label="Naive Outer Product", marker='o')
plt.plot(matrix_size, sve_1reg, label="1x1 SVE register", marker='o')
plt.plot(matrix_size, sve_2reg, label="1x2 SVE register", marker='o')
plt.plot(matrix_size, sve_4reg, label="1x4 SVE register", marker='o')
plt.plot(matrix_size, sve_8reg, label="1x8 SVE register", marker='o')
plt.plot(matrix_size, sve_4x4reg, label="4x1 SVE register", marker='o')
plt.plot(matrix_size, sve_4x8reg, label="4x2 SVE register", marker='o')
plt.plot(matrix_size, sve_4x12reg, label="4x3 SVE register", marker='o')
plt.plot(matrix_size, sve_4x16reg, label="4x4 SVE register", marker='o')
plt.plot(matrix_size, hybrid, label="Hybrid implementation", marker='o')
plt.plot(matrix_size, naive_impl, label="Naive Implementation", marker='x')
plt.plot(matrix_size, blas, label="OpenBLAS implementation", marker='x')


# Adding titles and labels
plt.title("Performnce of different attemps")
plt.xlabel("Matrix Size")
plt.ylabel("GFLOPS")
plt.legend()

# Show the plot
plt.grid(True)
plt.savefig("performance.png")
