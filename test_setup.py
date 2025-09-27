import numpy as np
import pandas as pd
import torch
from Bio import SeqIO
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# Test NumPy
print("Testing NumPy...")
arr = np.random.rand(3, 3)
print(f"Random 3x3 matrix:\n{arr}\n")

# Test PyTorch + GPU
print("Testing PyTorch...")
print(f"PyTorch version: {torch.__version__}")
print(f"MPS (Apple GPU) available: {torch.backends.mps.is_available()}")
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}\n")

# Test matplotlib
print("Testing Matplotlib...")
plt.figure(figsize=(6, 4))
sns.heatmap(arr, annot=True)
plt.title("Test Heatmap")
plt.savefig('test_plot.png')
plt.close()
print("Created test_plot.png\n")

print("All tests completed successfully!")