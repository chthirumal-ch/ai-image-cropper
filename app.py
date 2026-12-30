import streamlit as st
import cv2
import numpy as np
import fitz  # PyMuPDF
import io
import os
from PIL import Image
from ultralytics import YOLO

# ⚙️ Web Workspace Layout Initializer Configuration
st.set_page_config(page_title="Document Scanner Pro", page_icon="✂️", layout="centered")

st.title("✂️ DOCUMENT CROPPING")
st.write("Bhavani Xerox")

# 🧠 Check and load your private custom trained AI brain
MODEL_PATH = "best.pt"


@st.cache_resource
def load_custom_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"❌ Missing Core Model Weights: Could not locate '{MODEL_PATH}' in your repository root folder.")
        return None
    return YOLO(MODEL_PATH)


custom_ai_model = load_custom_model()


def order_points_obb(pts):
    """Consistent 4-point grouping allocation (top-left, top-right, bottom-right, bottom-left)"""
    pts = pts.reshape(4, 2)
    rect = np.zeros((4, 2), dtype="float32")
    x_sorted = pts[np.argsort(pts[:, 0]), :]
    left_most = x_sorted[:2, :]
    right_most = x_sorted[2:, :]

    tl = left_most[np.argmin(left_most[:, 1]), :]
    bl = left_most[np.argmax(left_most[:, 1]), :]
    tr = right_most[np.argmin(right_most[:, 1]), :]
    br = right_most[np.argmax(right_most[:, 1]), :]

    rect[0], rect[1], rect[2], rect[3] = tl, tr, br, bl
    return rect


def crop_document_with_v4_ai_hd(cv_image_input):
    """
    Tracks document edges using your custom AI brain, processes GrabCut boundary
    corrections, and returns crisp top-down array formats via high-fidelity interpolation.
    """
    if custom_ai_model is None:
        return Image.fromarray(cv2.cvtColor(cv_image_input, cv2.COLOR_BGR2RGB))

    orig_cv = cv_image_input.copy()
    h_orig, w_orig = cv_image_input.shape[:2]

    results = custom_ai_model(cv_image_input, verbose=False)
    doc_points = None

    for result in results:
        if result.obb is not None and len(result.obb.xyxyxyxy) > 0:
            raw_pts = result.obb.xyxyxyxy.cpu().numpy()
            first_doc_pts = raw_pts[0]
            doc_points = first_doc_pts.reshape(4, 2)
            break

    if doc_points is None:
        h_pad, w_pad = int(h_orig * 0.04), int(w_orig * 0.04)
        cropped_fallback = orig_cv[h_pad:h_orig-h_pad, w_pad:w_orig-w_pad]
        return Image.fromarray(cv2.cvtColor(cropped_fallback, cv2.COLOR_BGR2RGB))

    rect = order_points_obb(doc_points).reshape(4, 2)

    x_coords, y_coords = rect[:, 0], rect[:, 1]
    xmin, xmax = int(max(0, np.min(x_coords) - 15)), int(min(w_orig - 1, np.max(x_coords) + 15))
    ymin, ymax = int(max(0, np.min(y_coords) - 15)), int(min(h_orig - 1, np.max(y_coords) + 15))
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    mask = np.zeros(cv_image_input.shape[:2], np.uint8)

    rect_tuple = (xmin, ymin, xmax - xmin, ymax - ymin)
    cv2.grabCut(cv_image_input, mask, rect_tuple, bgdModel, fgdModel, 3, cv2.GC_INIT_WITH_RECT)

    refined_mask = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
    contours, _ = cv2.findContours(refined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) > 0:
        largest_cnt = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(largest_cnt, True)
        approx = cv2.approxPolyDP(largest_cnt, 0.015 * perimeter, True)
        if len(approx) == 4:
            rect = order_points_obb(approx.reshape(4, 2))
        else:
            center = np.mean(rect, axis=0)
            for i in range(4):
                rect[i] = center + (rect[i] - center) * 1.03

    rect = rect.reshape(4, 2)
    tl, tr, br, bl = rect[0], rect[1], rect[2], rect[3]

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = int(max(width_a, width_b))

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = int(max(height_a, height_b))

    dst = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]
    ], dtype="float32")

    transform_matrix = cv2.getPerspectiveTransform(rect.astype(np.float32), dst)
    warped_result = cv2.warpPerspective(orig_cv, transform_matrix, (max_width, max_height), flags=cv2.INTER_CUBIC)

    return Image.fromarray(cv2.cvtColor(warped_result, cv2.COLOR_BGR2RGB))


def process_files(files):
    """Crops every page, showing a progress bar. Returns (data, file_name, mime_type)."""
    progress_bar = st.progress(0, text="Counting pages...")

    total_pages = 0
    for file in files:
        if file.name.lower().endswith(".pdf"):
            with fitz.open(stream=file.getvalue(), filetype="pdf") as doc:
                total_pages += len(doc)
        else:
            total_pages += 1

    pages_done = []
    input_is_pdf = False
    base_name = "scanned_output"

    def update_progress():
        done = len(pages_done)
        percent = int(done * 100 / total_pages)
        progress_bar.progress(percent, text=f"{percent}% ({done} of {total_pages} pages done)")

    update_progress()

    for file in files:
        base_name = os.path.splitext(file.name)[0]

        if file.name.lower().endswith(".pdf"):
            input_is_pdf = True
            with fitz.open(stream=file.getvalue(), filetype="pdf") as pdf_document:
                for page in pdf_document:
                    pixmap = page.get_pixmap(dpi=150)
                    image_data = Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)
                    cv_img = cv2.cvtColor(np.array(image_data), cv2.COLOR_RGB2BGR)
                    pages_done.append(crop_document_with_v4_ai_hd(cv_img))
                    update_progress()
        else:
            file_bytes = np.frombuffer(file.getvalue(), dtype=np.uint8)
            cv_img = cv2.imdecode(file_bytes, 1)
            if cv_img is None:
                st.error(f"Could not read {file.name}. Please upload it again.")
                st.stop()
            pages_done.append(crop_document_with_v4_ai_hd(cv_img))
            update_progress()

    progress_bar.progress(100, text="Preparing your download...")

    # ROUTE 1: Single image gets packaged back as an ultra-sharp JPG
    if len(pages_done) == 1 and not input_is_pdf:
        img_buffer = io.BytesIO()
        pages_done[0].save(img_buffer, format="JPEG", quality=100, subsampling=0)
        return img_buffer.getvalue(), f"perfect_crop_{base_name}.jpg", "image/jpeg"

    # ROUTE 2 & 3: Bulk photos or PDFs compile into a unified print PDF
    pdf_compiler = fitz.open()
    for pil_page in pages_done:
        img_buffer = io.BytesIO()
        pil_page.save(img_buffer, format="JPEG", quality=98)
        with fitz.open(stream=img_buffer.getvalue(), filetype="jpeg") as img_doc:
            with fitz.open("pdf", img_doc.convert_to_pdf()) as page_pdf:
                pdf_compiler.insert_pdf(page_pdf)

    pdf_output_buffer = io.BytesIO()
    pdf_compiler.save(pdf_output_buffer)
    pdf_compiler.close()
    return pdf_output_buffer.getvalue(), f"cropped_bundle_{base_name}.pdf", "application/pdf"


# 📤 File Upload Tray Manager Panel
uploaded_files = st.file_uploader(
    "Upload image files or PDF documents here:",
    type=["png", "jpg", "jpeg", "pdf", "jfif"],
    accept_multiple_files=True
)

if uploaded_files:
    # Forget the old result whenever the uploaded files change
    file_key = tuple(f.file_id for f in uploaded_files)
    if st.session_state.get("file_key") != file_key:
        st.session_state.file_key = file_key
        st.session_state.processed_data = None

    # Phase A: User clicks "Clip Crop" to process the files
    if st.session_state.processed_data is None:
        if st.button("✂️ Clip Crop", type="primary", width="stretch"):
            data, output_name, mime_type = process_files(uploaded_files)
            st.session_state.processed_data = data
            st.session_state.output_name = output_name
            st.session_state.mime_type = mime_type
            st.rerun()

    # Phase B: Once processing completes, show the download button
    else:
        st.success("🎉 Custom AI crop optimization complete!")
        st.download_button(
            label="✂️⬇️ Download Document",
            data=st.session_state.processed_data,
            file_name=st.session_state.output_name,
            mime=st.session_state.mime_type,
            type="primary",
            width="stretch"
        )

        # Reset button to allow scanning a new document batch
        if st.button("🔄 Scan Another Document", width="stretch"):
            st.session_state.processed_data = None
            st.rerun()
