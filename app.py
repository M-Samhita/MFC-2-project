import streamlit as st
import cv2
import numpy as np

# -----------------------------
# Normalize (mean-std)
# -----------------------------
def normalize_image(img):
    mean = np.mean(img)
    std = np.std(img)
    if std == 0:
        return img.astype(np.float32)
    return ((img - mean) / std).astype(np.float32)

# -----------------------------
# Convert to display format
# -----------------------------
def to_display(img):
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    return img.astype(np.uint8)

# -----------------------------
# Image Registration
# -----------------------------
def register_images(ct, mri):
    ct = ct.astype(np.float32)
    mri = mri.astype(np.float32)

    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-6)

    try:
        _, warp_matrix = cv2.findTransformECC(
            ct, mri, warp_matrix, cv2.MOTION_AFFINE, criteria
        )

        aligned_mri = cv2.warpAffine(
            mri, warp_matrix, (ct.shape[1], ct.shape[0]),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
        )

        return ct, aligned_mri

    except:
        return ct, mri

# -----------------------------
# PCA Weight Calculation
# -----------------------------
def get_pca_weights(ct, mri):
    ct = cv2.resize(ct, (256, 256))
    mri = cv2.resize(mri, (256, 256))

    ct_norm = normalize_image(ct)
    mri_norm = normalize_image(mri)

    _, S_ct, _ = np.linalg.svd(ct_norm, full_matrices=False)
    _, S_mri, _ = np.linalg.svd(mri_norm, full_matrices=False)

    X = np.vstack((S_ct, S_mri))
    cov = np.cov(X)

    eigvals, eigvecs = np.linalg.eig(cov)
    weights = eigvecs[:, np.argmax(eigvals)]

    weights = weights / np.sum(weights)
    return weights[0], weights[1]

# -----------------------------
# Fusion
# -----------------------------
def fuse_images(ct, mri, w1, w2):
    ct = cv2.resize(ct, (256, 256)).astype(np.float32)
    mri = cv2.resize(mri, (256, 256)).astype(np.float32)

    ct_norm = normalize_image(ct)
    mri_norm = normalize_image(mri)

    fused = w1 * ct_norm + w2 * mri_norm
    fused = cv2.normalize(fused, None, 0, 255, cv2.NORM_MINMAX)

    return fused.astype(np.uint8)

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🧠 CT–MRI Image Fusion (PCA + SVD + Registration)")

ct_file = st.file_uploader("Upload CT Image", type=["png","jpg","jpeg"])
mri_file = st.file_uploader("Upload MRI Image", type=["png","jpg","jpeg"])

if ct_file and mri_file:
    # Read images
    ct = cv2.imdecode(np.frombuffer(ct_file.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    mri = cv2.imdecode(np.frombuffer(mri_file.read(), np.uint8), cv2.IMREAD_GRAYSCALE)

    # Step 1: Resize
    ct = cv2.resize(ct, (256, 256))
    mri = cv2.resize(mri, (256, 256))

    # Step 2: Register images
    ct, mri = register_images(ct, mri)

    # Step 3: PCA weights
    pca_w1, pca_w2 = get_pca_weights(ct, mri)

    # -----------------------------
    # Sidebar
    # -----------------------------
    st.sidebar.header("⚖️ Fusion Weights")

    mode = st.sidebar.radio("Mode", ["Auto (PCA)", "Manual"])

    if mode == "Auto (PCA)":
        w1, w2 = pca_w1, pca_w2
        st.sidebar.write(f"CT Weight: {w1:.2f}")
        st.sidebar.write(f"MRI Weight: {w2:.2f}")

    else:
        w1 = st.sidebar.slider("CT Contribution", 0.0, 1.0, float(pca_w1), 0.05)
        w2 = st.sidebar.slider("MRI Contribution", 0.0, 1.0, float(pca_w2), 0.05)

        total = w1 + w2
        if total != 0:
            w1 /= total
            w2 /= total

    # -----------------------------
    # Compression (NEW FEATURE)
    # -----------------------------
    st.sidebar.header("🗜️ Compression")
    quality = st.sidebar.slider("JPEG Quality", 10, 100, 80)

    # Step 4: Fusion
    fused = fuse_images(ct, mri, w1, w2)

    # Encode compressed image
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    result, encimg = cv2.imencode('.jpg', fused, encode_param)

    # Size comparison
    png_size = len(cv2.imencode(".png", fused)[1].tobytes()) / 1024
    jpeg_size = len(encimg.tobytes()) / 1024

    st.sidebar.write(f"PNG Size: {png_size:.2f} KB")
    st.sidebar.write(f"JPEG Size: {jpeg_size:.2f} KB")

    # -----------------------------
    # Display
    # -----------------------------
    ct_disp = to_display(ct)
    mri_disp = to_display(mri)

    st.subheader("🖼️ Results")
    st.image([ct_disp, mri_disp, fused],
             caption=["CT (Aligned)", "MRI (Aligned)", "Fused"],
             width=256)

    # Download compressed image
    st.download_button(
        label="Download Compressed Image",
        data=encimg.tobytes(),
        file_name="fused_compressed.jpg",
        mime="image/jpeg"
    )