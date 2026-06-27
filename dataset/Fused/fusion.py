import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# -----------------------------
# 1. Load Images
# -----------------------------
ct = cv2.imread("ct1.png", 0)     # CT image
mri = cv2.imread("mri1.jpg", 0)   # MRI image

# -----------------------------
# 2. Resize Images
# -----------------------------
ct = cv2.resize(ct, (256,256))
mri = cv2.resize(mri, (256,256))

ct = ct.astype(np.float32)
mri = mri.astype(np.float32)

# -----------------------------
# 3. PCA Weight Calculation
# -----------------------------
vector1 = ct.flatten()
vector2 = mri.flatten()

X = np.vstack((vector1, vector2)).T

pca = PCA(n_components=1)
pca.fit(X)

weights = np.abs(pca.components_[0])
weights = weights / np.sum(weights)

w1, w2 = weights

print("PCA Weights:")
print("CT weight:", w1)
print("MRI weight:", w2)

# -----------------------------
# 4. SVD Decomposition
# -----------------------------
U1, S1, V1 = np.linalg.svd(ct, full_matrices=False)
U2, S2, V2 = np.linalg.svd(mri, full_matrices=False)

# -----------------------------
# 5. Fuse Singular Values
# -----------------------------
Sf = w1*S1 + w2*S2

# -----------------------------
# 6. Reconstruct Fused Image
# -----------------------------
fused = np.dot(U1, np.dot(np.diag(Sf), V1))

# Normalize
fused = cv2.normalize(fused, None, 0, 255, cv2.NORM_MINMAX)
fused = fused.astype(np.uint8)

# -----------------------------
# 7. Display Results
# -----------------------------
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.title("CT Image")
plt.imshow(ct, cmap='gray')
plt.axis('off')

plt.subplot(1,3,2)
plt.title("MRI Image")
plt.imshow(mri, cmap='gray')
plt.axis('off')

plt.subplot(1,3,3)
plt.title("Fused Image")
plt.imshow(fused, cmap='gray')
plt.axis('off')

plt.show()

# -----------------------------
# 8. Save Fused Image
# -----------------------------
cv2.imwrite("fused_result.png", fused)

print("Fusion Completed. Image saved as fused_result.png")