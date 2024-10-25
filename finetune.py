import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Given data
data = [
    [4, 4, 20.16],
    [4, 8, 20.38],
    [4, 16, 20.38],
    [4, 32, 20.42],
    [4, 64, 20.08],
    [8, 4, 20.5],
    [8, 8, 20.5],
    [8, 16, 20.56],
    [8, 32, 20.52],
    [8, 64, 20.48],
    [16, 4, 20.52],
    [16, 8, 20.38],
    [16, 16, 20.48],
    [16, 32, 20.42],
    [16, 64, 20.36],
    [32, 4, 20.44],
    [32, 8, 20.44],
    [32, 16, 20.56],
    [32, 32, 20.16],
    [32, 64, 20.3],
    [64, 4, 20.38],
    [64, 8, 20.54],
    [64, 16, 20.54],
    [64, 32, 20.46],
    [64, 64, 20.44],
]

# Transform data into a 5x5 matrix
heatmap_data = np.zeros((5, 5))

row_labels = sorted(list(set([row[0] for row in data])))
col_labels = sorted(list(set([col[1] for col in data])))

for row in data:
    row_idx = row_labels.index(row[0])
    col_idx = col_labels.index(row[1])
    heatmap_data[row_idx, col_idx] = row[2]

# Create heatmap
plt.figure(figsize=(8, 6))
ax = sns.heatmap(heatmap_data, annot=True, fmt=".2f", xticklabels=col_labels, yticklabels=row_labels, cmap="YlGnBu")
ax.set_xlabel("MR")
ax.set_ylabel("NR")
plt.title("Parametric Searching")

plt.savefig("heatMap.png")
