"""
Streamlit Dashboard for Signature Detection POC
Visual interface to: review datasets, run detection, view results, manage MinIO.
"""

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="Signature Detection POC",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Sidebar Navigation ───────────────────────────────────────────────────────
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Overview", "📦 Dataset Manager", "🔍 Detect & Verify", "📊 Results", "⚙️ Storage (MinIO)"],
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Signature Detection POC v0.1**")
st.sidebar.markdown("YOLOv8 · OpenCV · MinIO")


# ─── Page: Overview ──────────────────────────────────────────────────────────
if page == "🏠 Overview":
    st.title("✍️ Signature Detection POC")
    st.markdown(
        "End-to-end pipeline for detecting, enhancing, and verifying signatures "
        "from forms, cheques, and agreements using YOLOv8."
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Model", "YOLOv8n (base)")
    with col2:
        raw_count = len(list(Path("data/raw").rglob("*.jpg"))) if Path("data/raw").exists() else 0
        st.metric("Images in raw/", raw_count)
    with col3:
        aug_count = len(list(Path("data/augmented").rglob("*.jpg"))) if Path("data/augmented").exists() else 0
        st.metric("Augmented images", aug_count)
    with col4:
        result_count = len(list(Path("outputs/reports").rglob("*.json"))) if Path("outputs/reports").exists() else 0
        st.metric("Detection reports", result_count)

    st.markdown("### Pipeline")
    st.markdown("""
    1. **Dataset** — download from Kaggle + import your 100 manual samples
    2. **Augmentation** — expand dataset ~12x for training
    3. **Training** — fine-tune YOLOv8 on your signature data
    4. **Inference** — quality check → enhancement → detect → isolate
    5. **Storage** — upload to MinIO with presigned URLs
    6. **API** — FastAPI REST endpoint for integration
    """)

    st.markdown("### Quick Start")
    st.code("""
# 1. Set up
cp .env.example .env  # fill in your MinIO + Kaggle credentials
pip install -r requirements.txt

# 2. Get data
python src/dataset/kaggle_downloader.py --list
python src/dataset/kaggle_downloader.py --download robinreni/signature-verification-dataset
python src/dataset/kaggle_downloader.py --import-manual /path/to/your/100/images

# 3. Augment + split
python scripts/prepare_data.py

# 4. Train
python scripts/train.py --epochs 100

# 5. Run pipeline on an image
python scripts/run_pipeline.py --image path/to/form.jpg

# 6. Start API
python api.py

# 7. Start this dashboard
streamlit run dashboard.py
    """, language="bash")


# ─── Page: Dataset Manager ────────────────────────────────────────────────────
elif page == "📦 Dataset Manager":
    st.title("📦 Dataset Manager")

    tab1, tab2, tab3 = st.tabs(["Kaggle Datasets", "Import Manual", "Preview"])

    with tab1:
        st.markdown("### Recommended Kaggle Datasets")
        datasets = [
            {"id": "robinreni/signature-verification-dataset", "desc": "1600 genuine + forged, 55 users", "size": "~45MB", "priority": "⭐⭐⭐"},
            {"id": "ishaanv/SigNet", "desc": "4000 genuine + 4000 forged", "size": "~120MB", "priority": "⭐⭐⭐"},
            {"id": "divyanshrai3101/handwritten-signatures", "desc": "Multi-author signatures", "size": "~30MB", "priority": "⭐⭐"},
            {"id": "patrickaudriaz/tobacco800", "desc": "Real document forms with signatures", "size": "~200MB", "priority": "⭐⭐"},
        ]
        for ds in datasets:
            col1, col2, col3, col4 = st.columns([3, 3, 1, 1])
            col1.write(f"**{ds['id']}**")
            col2.write(ds["desc"])
            col3.write(ds["size"])
            col4.write(ds["priority"])

        st.markdown("---")
        dataset_id = st.text_input("Kaggle Dataset ID", placeholder="owner/dataset-name")
        if st.button("Download Dataset") and dataset_id:
            st.info(
                f"Run in terminal:\n```\npython src/dataset/kaggle_downloader.py --download {dataset_id}\n```"
            )

    with tab2:
        st.markdown("### Import Your 100 Manual Samples")
        st.markdown(
            "Place your manually labelled images in a folder. "
            "If you have YOLO labels (`.txt` files), include them alongside the images."
        )
        manual_dir = st.text_input("Path to your image folder", placeholder="/path/to/my/signatures")
        label = st.text_input("Dataset label", value="batch1")
        if st.button("Import") and manual_dir:
            st.info(
                f"Run:\n```\npython src/dataset/kaggle_downloader.py "
                f"--import-manual {manual_dir}\n```"
            )

    with tab3:
        st.markdown("### Preview Local Datasets")
        preview_dir = Path("data/preview")
        if preview_dir.exists():
            subdirs = sorted([d for d in preview_dir.iterdir() if d.is_dir()])
            if subdirs:
                selected = st.selectbox("Select dataset", [d.name for d in subdirs])
                ds_dir = preview_dir / selected
                images = sorted(list(ds_dir.glob("*.jpg")) + list(ds_dir.glob("*.png")))
                if images:
                    cols = st.columns(4)
                    for i, img_path in enumerate(images[:16]):
                        img = cv2.imread(str(img_path))
                        if img is not None:
                            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                            cols[i % 4].image(img_rgb, caption=img_path.name, use_column_width=True)
            else:
                st.info("No preview data yet. Download a dataset first.")
        else:
            st.info("No preview directory found. Download a dataset first.")


# ─── Page: Detect & Verify ────────────────────────────────────────────────────
elif page == "🔍 Detect & Verify":
    st.title("🔍 Detect & Verify")

    uploaded = st.file_uploader(
        "Upload an image (form, cheque, agreement...)",
        type=["jpg", "jpeg", "png"],
    )

    conf_threshold = st.slider("Confidence threshold", 0.1, 0.95, 0.5, 0.05)
    enhance_always = st.checkbox("Force enhancement (even on good-quality images)", False)

    if uploaded:
        contents = uploaded.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is not None:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Original image**")
                st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_column_width=True)

            with st.spinner("Running pipeline..."):
                try:
                    from src.enhancement.enhancer import QualityAssessor, ImageEnhancer
                    assessor = QualityAssessor()
                    enhancer = ImageEnhancer()

                    quality = assessor.assess(image)
                    st.info(
                        f"Quality: Grade **{quality.grade}** ({quality.overall_score:.1f}/100) — "
                        f"Blur: {quality.blur_score:.0f} | Contrast: {quality.contrast_score:.0f}"
                    )

                    if quality.needs_enhancement or enhance_always:
                        enhanced = enhancer.enhance(image, quality)
                        with col2:
                            st.markdown("**Enhanced image**")
                            st.image(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB), use_column_width=True)
                    else:
                        enhanced = image
                        with col2:
                            st.markdown("**No enhancement needed**")
                            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_column_width=True)

                    st.markdown("---")
                    st.markdown("### Detection Result")

                    # Try to run actual detection if model available
                    try:
                        from src.detection.detector import SignatureDetector
                        detector = SignatureDetector(confidence=conf_threshold)
                        result = detector.predict(enhanced, image_path=uploaded.name)
                        annotated = detector.draw_results(enhanced, result)
                        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_column_width=True)

                        verdict_color = "green" if result.verified else "orange" if result.has_signature else "red"
                        verdict_text = "✅ VERIFIED" if result.verified else ("⚠️ DETECTED (low confidence)" if result.has_signature else "❌ NOT FOUND")
                        st.markdown(f"**Verdict:** :{verdict_color}[{verdict_text}]")

                        if result.detections:
                            st.markdown("**Detections:**")
                            for d in result.detections:
                                st.write(f"- {d.class_name}: {d.confidence:.0%} confidence at {d.bbox}")
                    except Exception as e:
                        st.warning(
                            f"Detection model not ready: {e}\n\n"
                            "Train the model first with: `python scripts/train.py`"
                        )

                except Exception as e:
                    st.error(f"Pipeline error: {e}")


# ─── Page: Results ────────────────────────────────────────────────────────────
elif page == "📊 Results":
    st.title("📊 Detection Results")

    reports_dir = Path("outputs/reports")
    if not reports_dir.exists() or not list(reports_dir.glob("*.json")):
        st.info("No results yet. Run detection on some images first.")
    else:
        report_files = sorted(reports_dir.glob("*.json"), reverse=True)
        selected = st.selectbox("Select report", [f.name for f in report_files])
        report_path = reports_dir / selected

        with open(report_path) as f:
            report = json.load(f)

        col1, col2, col3, col4 = st.columns(4)
        det = report.get("detection", {})
        qual = report.get("quality", {})
        col1.metric("Verified", "Yes" if det.get("verified") else "No")
        col2.metric("Signatures found", det.get("signature_count", 0))
        col3.metric("Quality grade", qual.get("grade", "?"))
        col4.metric("Total time", f"{report.get('total_ms', 0):.0f}ms")

        with st.expander("Full report JSON"):
            st.json(report)

        # Show annotated image if exists
        ann_path = report.get("output", {}).get("annotated")
        if ann_path and Path(ann_path).exists():
            img = cv2.imread(ann_path)
            if img is not None:
                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Annotated", use_column_width=True)

        # Show signature crops
        crops = report.get("output", {}).get("signature_crops", [])
        if crops:
            st.markdown("### Isolated Signatures")
            cols = st.columns(min(len(crops), 4))
            for i, crop_path in enumerate(crops):
                if Path(crop_path).exists():
                    img = cv2.imread(crop_path)
                    if img is not None:
                        cols[i % 4].image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                                          caption=f"Signature {i+1}", use_column_width=True)


# ─── Page: Storage (MinIO) ────────────────────────────────────────────────────
elif page == "⚙️ Storage (MinIO)":
    st.title("⚙️ MinIO Storage")

    st.markdown("""
    ### Start MinIO locally with Docker
    ```bash
    docker run -p 9000:9000 -p 9001:9001 \\
      -e MINIO_ROOT_USER=minioadmin \\
      -e MINIO_ROOT_PASSWORD=minioadmin \\
      minio/minio server /data --console-address ':9001'
    ```
    Then open MinIO Console at **http://localhost:9001**
    """)

    st.markdown("### Connection Status")
    try:
        from src.storage.minio_client import MinioStorageClient
        client = MinioStorageClient()
        health = client.health_check()
        if health["status"] == "connected":
            st.success(f"Connected to {health['endpoint']} — bucket: {health['bucket']}")
            st.metric("Detection runs stored", health.get("detection_runs", 0))

            if st.button("List runs"):
                runs = client.list_runs()
                if runs:
                    for run in runs:
                        st.write(f"• {run['run_id']}")
                else:
                    st.info("No runs stored yet")
        else:
            st.error(f"Not connected: {health.get('error', health['status'])}")
    except Exception as e:
        st.error(f"MinIO not available: {e}")

    st.markdown("---")
    st.markdown("### Configuration")
    st.markdown("Edit `.env` to configure MinIO connection:")
    st.code("""
MINIO_ENDPOINT=localhost:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin
MINIO_BUCKET_NAME=signature-poc
MINIO_SECURE=false
    """)
