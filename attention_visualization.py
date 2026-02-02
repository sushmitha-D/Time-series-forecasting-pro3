
import numpy as np, matplotlib.pyplot as plt
A=np.load("attention.npy")
plt.figure(figsize=(8,4))
plt.imshow(A[:20],aspect="auto")
plt.colorbar()
plt.title("Learned Attention Weights (Test Samples)")
plt.xlabel("Time Steps"); plt.ylabel("Samples")
plt.show()
