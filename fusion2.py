import cv2
import numpy as np
import os
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# -----------------------------
# Fusion Function
# -----------------------------
import cv2
import numpy as np
from sklearn.decomposition import PCA

def fuse_images(ct_path, mri_path, output_path):
    # Load grayscale images
    ct = cv2.imread(ct_path, 0)
    mri = cv2.imread(mri_path, 0)

    if ct is None or mri is None:
        print(f"❌ Could not read {ct_path} or {mri_path}")
        return None

    # Step 1: Normalize both images
    ct = cv2.normalize(ct, None, 0, 1, cv2.NORM_MINMAX).astype(np.float32)
    mri = cv2.normalize(mri, None, 0, 1, cv2.NORM_MINMAX).astype(np.float32)

    # Resize to same size
    ct = cv2.resize(ct, (256,256))
    mri = cv2.resize(mri, (256,256))

    # Step 2: Apply SVD
    Uc, Sc, Vc = np.linalg.svd(ct, full_matrices=False)
    Um, Sm, Vm = np.linalg.svd(mri, full_matrices=False)

    # Step 3: Extract diagonal values (Snew vectors)
    SCTnew = np.diag(Sc)
    SMRInew = np.diag(Sm)

    # Flatten to 1D vectors
    SCTnew = Sc.reshape(1, -1)
    SMRInew = Sm.reshape(1, -1)

    # Step 4: PCA on the two vectors
    X = np.vstack((SCTnew, SMRInew))
    pca = PCA(n_components=2)
    pca.fit(X)

    # Step 5: Eigenvectors as weights
    Ev1, Ev2 = pca.components_[0][0], pca.components_[0][1]

    # Step 6: Fuse images
    fused = Ev1 * ct + Ev2 * mri
    fused = cv2.normalize(fused, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    cv2.imwrite(output_path, fused)
    return fused


# -----------------------------
# Dataset Processing
# -----------------------------
trainA_folder = "archive/Dataset/images/trainA"
trainB_folder = "archive/Dataset/images/trainB"
output_folder = "archive/Dataset/fused_results"
os.makedirs(output_folder, exist_ok=True)

trainA_files = sorted(os.listdir(trainA_folder))
trainB_files = sorted(os.listdir(trainB_folder))

# Fuse corresponding pairs
for idx, (a_file, b_file) in enumerate(zip(trainA_files, trainB_files), start=1):
    a_path = os.path.join(trainA_folder, a_file)
    b_path = os.path.join(trainB_folder, b_file)
    output_path = os.path.join(output_folder, f"fused_{a_file.split('.')[0]}.png")

    # You can force equal weights by passing manual_weights=(0.5,0.5)
    fused = fuse_images(a_path, b_path, output_path, manual_weights=(0.5,0.5))
    if fused is not None:
        print(f"[{idx}/{len(trainA_files)}] Fused {a_file} + {b_file} → {output_path}")

print("✅ Fusion completed for trainA/trainB dataset.")