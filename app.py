import io
import os
import json
from typing import Optional, Dict, Any, List

import pandas as pd
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from ocr_utils import (
    get_tesseract_config,
    extract_text_and_preview,
    parse_transcript_text,
)
from db import upsert_student, list_students, get_student_by_id, get_all_students_with_ocr
from evaluation import (
    calculate_metrics,
    build_confusion_matrix_char_level,
    build_confusion_matrix_word_level,
)

# Custom CSS for better UI
st.set_page_config(
    page_title="Quản lý hồ sơ HSSV bằng OCR",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="📄"
)

# Inject custom CSS
st.markdown("""
<style>
    /* Page background */
    body {
        background-color: #f8fafc;
        color: #2d3748;
        font-family: 'Segoe UI', 'Roboto', sans-serif;
    }

    section.main > div {
        background-color: #ffffff;
        border-radius: 16px;
        padding: 1.5rem 2rem 2.5rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
        margin-bottom: 2rem;
    }

    /* Main title styling */
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
        text-align: center;
    }
    
    /* Card styling */
    .info-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 1rem 0;
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2d3748;
        margin-top: 2rem;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #667eea;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    /* Input fields */
    .stTextInput > div > div > input {
        border-radius: 8px;
        border: 2px solid #e2e8f0;
        padding: 0.5rem;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    /* Text area */
    .stTextArea > div > div > textarea {
        border-radius: 8px;
        border: 2px solid #e2e8f0;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f7fafc 0%, #edf2f7 100%);
    }
    
    /* Success/Error messages */
    .stSuccess {
        border-radius: 8px;
        padding: 1rem;
    }
    
    .stError {
        border-radius: 8px;
        padding: 1rem;
    }
    
    /* File uploader */
    .uploadedFile {
        border-radius: 8px;
        padding: 1rem;
        background: #f7fafc;
        margin: 0.5rem 0;
    }
    div[data-testid="stFileUploadDropzone"] > div > div:first-child {
        color: transparent !important;
        position: relative;
    }
    div[data-testid="stFileUploadDropzone"] > div > div:first-child::after {
        content: "Kéo và thả tệp tại đây";
        color: #2d3748;
        font-weight: 600;
        display: block;
        text-align: center;
    }
    div[data-testid="stFileUploadDropzone"] > div > div:nth-child(2) {
        color: transparent !important;
        position: relative;
    }
    div[data-testid="stFileUploadDropzone"] > div > div:nth-child(2)::after {
        content: "Giới hạn 200MB mỗi tệp • JPG, JPEG, PNG, PDF";
        color: #4a5568;
        display: block;
        text-align: center;
        font-size: 0.85rem;
    }
    
    /* Dataframe styling */
    .dataframe {
        border-radius: 8px;
        overflow: hidden;
    }
    
    /* Info boxes */
    .stInfo {
        border-radius: 8px;
        border-left: 4px solid #667eea;
    }
    
    /* Warning boxes */
    .stWarning {
        border-radius: 8px;
        border-left: 4px solid #f6ad55;
    }
</style>
""", unsafe_allow_html=True)

# Main title with icon
st.markdown('<h1 class="main-title">📄 Quản lý Hồ sơ HSSV bằng OCR</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: #718096; font-size: 1.1rem; margin-bottom: 2rem;">Scan và trích xuất thông tin từ bảng điểm tự động</p>', unsafe_allow_html=True)

# Tabs for main features
tab1, tab2 = st.tabs(["📝 Quản lý Hồ sơ", "📊 Đánh giá Mô hình OCR"])

# Sidebar: diagnostics
tess_conf = get_tesseract_config()
with st.sidebar:
    st.markdown("### 🔧 Chuẩn đoán OCR")
    st.markdown("---")
    
    # Status indicators
    if tess_conf.get("tesseract_cmd"):
        st.success("✅ Tesseract đã sẵn sàng")
    else:
        st.error("❌ Chưa tìm thấy Tesseract")
    
    if tess_conf.get("available_langs"):
        st.success(f"✅ Ngôn ngữ: {', '.join(tess_conf.get('available_langs', [])[:3])}")
    else:
        st.warning("⚠️ Chưa có dữ liệu ngôn ngữ")
    
    st.markdown("---")
    with st.expander("📋 Chi tiết cấu hình"):
        st.json({
            "tesseract_cmd": tess_conf.get("tesseract_cmd"),
            "tessdata_prefix": tess_conf.get("tessdata_prefix"),
            "available_langs": tess_conf.get("available_langs"),
        })

# Global warning if OCR is not ready
if not tess_conf.get("tesseract_cmd"):
    st.warning(
        "⚠️ **Không tìm thấy Tesseract.** Vui lòng cài Tesseract-OCR (Windows: `C:\\Program Files\\Tesseract-OCR\\tesseract.exe`)"
    )
elif not tess_conf.get("available_langs"):
    st.warning(
        "⚠️ **Chưa dò được dữ liệu ngôn ngữ.** Khuyến nghị thêm `vie.traineddata` để OCR tiếng Việt."
    )

with tab1:
    # Info card
    st.markdown("""
    <div class="info-card">
        <h3 style="margin-top: 0; color: #2d3748;">📌 Hướng dẫn sử dụng</h3>
        <ul style="color: #4a5568; line-height: 1.8;">
            <li>Tải ảnh/PDF bảng điểm để trích xuất thông tin tự động</li>
            <li>Ứng dụng ưu tiên ngôn ngữ <code>vie+eng</code> nếu có</li>
            <li>Sau khi OCR, bạn có thể chỉnh sửa thông tin trước khi lưu vào CSDL</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<h2 class="section-header">📤 Tải lên bảng điểm</h2>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Chọn bảng điểm (jpg, png, pdf)", 
        type=["jpg", "jpeg", "png", "pdf"],
        help="Hỗ trợ định dạng: JPG, JPEG, PNG, PDF (tối đa 200MB)"
    ) 

    extracted: Dict[str, Any] = {}
    preview_image_bytes: Optional[bytes] = None
    ocr_text: Optional[str] = None
    lang_used: Optional[str] = None
    error_msg: Optional[str] = None

    if uploaded is not None:
        with st.spinner("🔄 Đang xử lý OCR..."):
            try:
                file_bytes = uploaded.read()
                ocr_text, preview_image_bytes, lang_used = extract_text_and_preview(
                    file_bytes, uploaded.name
                )
                extracted = parse_transcript_text(ocr_text or "")
            except Exception as e:
                error_msg = f"OCR lỗi: {e}"
                if not tess_conf.get("tesseract_cmd"):
                    error_msg += " – Chưa có Tesseract"
                elif not tess_conf.get("available_langs"):
                    error_msg += " – Thiếu dữ liệu ngôn ngữ trong tessdata"

    # Preview and OCR Results Section
    if uploaded is not None:
        st.markdown('<h2 class="section-header">📊 Kết quả OCR</h2>', unsafe_allow_html=True)
        col_left, col_right = st.columns([1, 1])

        with col_left:
            st.markdown("### 🖼️ Preview ảnh")
            if preview_image_bytes:
                st.image(
                    preview_image_bytes,
                    caption=f"📄 {uploaded.name}" if uploaded else None,
                    use_column_width=True
                )
            else:
                st.info("⏳ Chưa có ảnh hoặc OCR chưa chạy.")

        with col_right:
            st.markdown("### 📝 Văn bản OCR")
            if error_msg:
                st.error(f"❌ {error_msg}")
            st.text_area(
                "Nội dung đã nhận dạng", 
                value=ocr_text or "", 
                height=300,
                label_visibility="collapsed",
                key="ocr_result_text"
            )
            if lang_used:
                st.caption(f"🌐 Ngôn ngữ OCR: **{lang_used}**")
            if ocr_text:
                download_name = (
                    os.path.splitext(uploaded.name)[0] if uploaded and uploaded.name else "ocr_ket_qua"
                )
                st.download_button(
                    "💾 Tải văn bản OCR (.txt)",
                    data=ocr_text.encode("utf-8"),
                    file_name=f"{download_name}.txt",
                    mime="text/plain",
                    use_container_width=True
                )

    # Form Section
    st.markdown('<h2 class="section-header">✏️ Kết quả trích xuất</h2>', unsafe_allow_html=True)
    st.markdown('<p style="color: #718096; margin-bottom: 1.5rem;">Chỉnh sửa thông tin trước khi lưu vào cơ sở dữ liệu</p>', unsafe_allow_html=True)

    # Form in columns for better layout
    col1, col2 = st.columns(2)

    with col1:
        full_name = st.text_input(
            "👤 Họ tên", 
            value=extracted.get("full_name") or "",
            placeholder="Nhập họ tên đầy đủ"
        )
        student_id = st.text_input(
            "🆔 Mã sinh viên", 
            value=extracted.get("student_id") or "",
            placeholder="Nhập mã sinh viên"
        )
        dob = st.text_input(
            "📅 Ngày sinh (dd/mm/yyyy)", 
            value=extracted.get("dob") or "",
            placeholder="VD: 01/01/2002"
        )

    with col2:
        major = st.text_input(
            "🎓 Ngành", 
            value=extracted.get("major") or "",
            placeholder="Nhập tên ngành học"
        )
        gpa = st.text_input(
            "⭐ GPA", 
            value=extracted.get("gpa") or "",
            placeholder="VD: 3.50"
        )

    # Courses editor
    st.markdown("### 📚 Bảng điểm chi tiết")
    course_columns = ["course_code", "course_name", "credits", "score", "letter_grade"]
    courses_data = extracted.get("courses") or []

    # Use session state to preserve data across reruns
    # Update when new file is uploaded or if no data in session state
    if uploaded is not None:
        # New file uploaded, update with OCR results
        if courses_data:
            st.success(f"✅ Đã tự động đọc được **{len(courses_data)}** học phần từ bảng điểm!")
            courses_df = pd.DataFrame(courses_data)
            # Ensure all required columns exist
            for col in course_columns:
                if col not in courses_df.columns:
                    courses_df[col] = None
            courses_df = courses_df[course_columns]
            # Ensure numeric columns have proper dtype
            courses_df["credits"] = pd.to_numeric(courses_df["credits"], errors="coerce")
            courses_df["score"] = pd.to_numeric(courses_df["score"], errors="coerce")
            # Remove rows where all values are empty/None
            courses_df = courses_df.dropna(how="all")
            # Reset to empty if all rows were removed
            if len(courses_df) == 0:
                courses_df = pd.DataFrame(columns=course_columns)
        else:
            st.info("ℹ️ Chưa đọc được dữ liệu bảng điểm. Bạn có thể thêm thủ công bên dưới.")
            courses_df = pd.DataFrame(columns=course_columns)
        st.session_state.courses_df = courses_df
        st.session_state.last_uploaded_file = uploaded.name
    elif "courses_df" not in st.session_state:
        # No data in session state, initialize with empty DataFrame
        courses_df = pd.DataFrame(columns=course_columns)
        st.session_state.courses_df = courses_df
    else:
        # Keep existing data if no new file
        courses_df = st.session_state.courses_df

    # Display editor - start with 1 empty row if no data, otherwise show actual data
    # This allows users to add rows dynamically without pre-populating many empty rows
    if len(courses_df) == 0:
        # Start with just 1 empty row for data entry
        courses_df = pd.DataFrame([{col: "" for col in course_columns}], columns=course_columns)

    courses_editor = st.data_editor(
        courses_df,
        use_container_width=True,
        num_rows="dynamic",
        column_config={
            "course_code": st.column_config.TextColumn("Mã HP", help="Ví dụ: INT101"),
            "course_name": st.column_config.TextColumn("Tên học phần"),
            "credits": st.column_config.NumberColumn("Tín chỉ", min_value=0, step=1, format="%d"),
            "score": st.column_config.NumberColumn("Điểm", format="%.2f"),
            "letter_grade": st.column_config.TextColumn("Điểm chữ", help="Ví dụ: A, B+, C"),
        },
        key="courses_editor",
        disabled=False,
    )
    # Update session state with edited data
    st.session_state.courses_df = courses_editor

    # Save button
    col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
    with col_btn2:
        if st.button("💾 Lưu hồ sơ", use_container_width=True):
            if not student_id.strip():
                st.error("❌ Vui lòng nhập Mã sinh viên!")
            elif not full_name.strip():
                st.error("❌ Vui lòng nhập Họ tên!")
            else:
                record = {
                    "student_id": student_id.strip(),
                    "full_name": full_name.strip(),
                    "dob": dob.strip(),
                    "major": major.strip(),
                    "gpa": (gpa.strip() or None),
                    "raw_ocr": ocr_text or "",
                }
                if isinstance(courses_editor, pd.DataFrame):
                    course_records = courses_editor.to_dict(orient="records")
                else:
                    course_records = courses_editor or []
                # Remove empty rows
                cleaned_courses = []
                for row in course_records:
                    if not any(str(row.get(col, "")).strip() for col in course_columns):
                        continue
                    cleaned_courses.append(
                        {
                            "course_code": str(row.get("course_code", "")).strip(),
                            "course_name": str(row.get("course_name", "")).strip(),
                            "credits": str(row.get("credits", "")).strip(),
                            "score": str(row.get("score", "")).strip(),
                            "letter_grade": str(row.get("letter_grade", "")).strip(),
                        }
                    )
                record["course_details"] = json.dumps(cleaned_courses, ensure_ascii=False)
                ok, msg = upsert_student(record)
                if ok:
                    st.success("✅ Đã lưu hồ sơ thành công!")
                    st.balloons()
                    # Tự động reload để cập nhật danh sách
                    st.rerun()
                else:
                    st.error(f"❌ Lỗi lưu: {msg}")

    # Student List Section
    st.markdown("---")
    st.markdown('<h2 class="section-header">📋 Danh sách hồ sơ</h2>', unsafe_allow_html=True)

    # Search bar
    search_col1, search_col2 = st.columns([3, 1])
    with search_col1:
        q = st.text_input(
            "🔍 Tìm kiếm", 
            placeholder="Nhập họ tên hoặc mã sinh viên...",
            label_visibility="collapsed"
        )

    rows = list_students(q)

    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(
            df, 
            use_container_width=True,
            hide_index=True,
            height=560,
            column_config={
                "student_id": "🆔 Mã SV",
                "full_name": "👤 Họ tên",
                "dob": "📅 Ngày sinh",
                "major": "🎓 Ngành",
                "gpa": st.column_config.NumberColumn(
                    "⭐ GPA",
                    format="%.2f"
                ),
                "created_at": "📆 Ngày tạo"
            }
        )
        st.caption(f"📊 Tổng cộng: **{len(df)}** hồ sơ")

        # Download button for CSV export
        csv_data = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️ Tải danh sách hồ sơ (.csv)",
            data=csv_data,
            file_name="danh_sach_hssv.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.info("📭 Chưa có hồ sơ nào. Hãy tải lên bảng điểm và lưu hồ sơ đầu tiên!")

with tab2:
    st.markdown('<h2 class="section-header">📊 Đánh giá Mô hình OCR</h2>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-card">
        <h3 style="margin-top: 0; color: #2d3748;">📌 Hướng dẫn đánh giá</h3>
        <ul style="color: #4a5568; line-height: 1.8;">
            <li>Chọn một hồ sơ đã lưu trong database làm Ground Truth (dữ liệu thực tế)</li>
            <li>Tải ảnh/PDF mới để OCR và so sánh với dữ liệu đã lưu</li>
            <li>Hệ thống sẽ tự động tính toán các chỉ số: Accuracy, Precision, Recall, F1-Score</li>
            <li>Hiển thị Ma trận nhầm lẫn (Confusion Matrix) ở mức ký tự và từ</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Get all students with OCR data for ground truth selection
    students_with_ocr = get_all_students_with_ocr()
    ground_truth = None
    ground_truth_data = None
    
    if not students_with_ocr:
        st.warning("⚠️ Chưa có hồ sơ nào có dữ liệu OCR trong database. Vui lòng lưu ít nhất một hồ sơ từ tab 'Quản lý Hồ sơ' trước.")
    else:
        # Select Ground Truth from saved records
        st.markdown('<h3 class="section-header">📋 Chọn Hồ sơ làm Ground Truth</h3>', unsafe_allow_html=True)
        
        # Create options for dropdown
        student_options = {
            f"{s['student_id']} - {s['full_name']} ({s['created_at']})": s['student_id']
            for s in students_with_ocr
        }
        
        selected_student_key = st.selectbox(
            "Chọn hồ sơ đã lưu làm Ground Truth (dữ liệu thực tế):",
            options=list(student_options.keys()),
            help="Chọn hồ sơ đã được OCR và lưu trước đó để làm dữ liệu thực tế so sánh"
        )
        
        selected_student_id = student_options[selected_student_key] if selected_student_key else None
        
        if selected_student_id:
            ground_truth_data = get_student_by_id(selected_student_id)
            if ground_truth_data and ground_truth_data.get("raw_ocr"):
                ground_truth = ground_truth_data.get("raw_ocr", "")
                st.info(f"✅ Đã chọn hồ sơ: **{ground_truth_data.get('full_name', 'N/A')}** (MSSV: {selected_student_id})")
                
                with st.expander("👁️ Xem Ground Truth đã chọn"):
                    st.text_area(
                        "Văn bản OCR đã lưu (Ground Truth)",
                        value=ground_truth,
                        height=150,
                        label_visibility="collapsed",
                        disabled=True,
                        key="eval_ground_truth_view"
                    )
            else:
                st.error("❌ Hồ sơ được chọn không có dữ liệu OCR.")
                ground_truth = None
    
    # Upload image for OCR
    st.markdown('<h3 class="section-header">📤 Tải lên ảnh/PDF mới để đánh giá</h3>', unsafe_allow_html=True)
    eval_uploaded = st.file_uploader(
        "Chọn ảnh/PDF mới để OCR và so sánh",
        type=["jpg", "jpeg", "png", "pdf"],
        help="Tải lên ảnh/PDF mới (có thể là cùng hoặc khác với ảnh đã lưu) để OCR và so sánh với Ground Truth",
        key="eval_upload"
    )
    
    eval_ocr_text = None
    eval_preview = None
    eval_lang = None
    
    if eval_uploaded is not None:
        with st.spinner("🔄 Đang xử lý OCR..."):
            try:
                file_bytes = eval_uploaded.read()
                eval_ocr_text, eval_preview, eval_lang = extract_text_and_preview(
                    file_bytes, eval_uploaded.name
                )
                if eval_ocr_text:
                    st.success(f"✅ Đã OCR thành công! Ngôn ngữ: **{eval_lang}**")
            except Exception as e:
                st.error(f"❌ Lỗi OCR: {e}")
    
    # Evaluation section
    if eval_ocr_text and ground_truth:
        st.markdown('<h3 class="section-header">📈 Kết quả Đánh giá</h3>', unsafe_allow_html=True)
        
        # Calculate metrics
        metrics = calculate_metrics(ground_truth, eval_ocr_text)
        
        # Display metrics in columns
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accuracy (Ký tự)", f"{metrics['accuracy']*100:.2f}%")
        with col2:
            st.metric("Accuracy (Từ)", f"{metrics['word_accuracy']*100:.2f}%")
        with col3:
            st.metric("Precision", f"{metrics['precision']*100:.2f}%")
        with col4:
            st.metric("Recall", f"{metrics['recall']*100:.2f}%")
        
        col5, col6 = st.columns(2)
        with col5:
            st.metric("F1-Score", f"{metrics['f1_score']*100:.2f}%")
        with col6:
            st.metric("Tỷ lệ lỗi", f"{metrics['error_rate']*100:.2f}%")
        
        # Detailed metrics
        with st.expander("📊 Chi tiết Metrics"):
            st.write("**Mức ký tự:**")
            st.write(f"- Ký tự đúng: {metrics['correct_chars']}/{metrics['total_chars']}")
            st.write(f"- Số lỗi: {metrics['errors']}")
            st.write(f"- Độ dài Ground Truth: {metrics['ground_truth_length']} ký tự")
            st.write(f"- Độ dài OCR: {metrics['ocr_length']} ký tự")
            
            st.write("**Mức từ:**")
            st.write(f"- Từ đúng: {metrics['correct_words']}/{metrics['total_words']}")
            st.write(f"- Số lỗi từ: {metrics['word_errors']}")
            st.write(f"- Số từ Ground Truth: {metrics['ground_truth_words']}")
            st.write(f"- Số từ OCR: {metrics['ocr_words']}")
        
        # Confusion Matrix
        st.markdown('<h3 class="section-header">🔢 Ma trận Nhầm lẫn (Confusion Matrix)</h3>', unsafe_allow_html=True)
        
        matrix_type = st.radio(
            "Chọn loại ma trận:",
            ["Mức Ký tự (Character-level)", "Mức Từ (Word-level)"],
            horizontal=True
        )
        
        if matrix_type == "Mức Ký tự (Character-level)":
            try:
                cm_matrix, labels = build_confusion_matrix_char_level(ground_truth, eval_ocr_text)
                
                # Limit labels for display (too many characters can make it unreadable)
                if len(labels) > 50:
                    st.warning(f"⚠️ Có quá nhiều ký tự ({len(labels)}). Chỉ hiển thị top 50 ký tự phổ biến nhất.")
                    # Get top characters by frequency
                    char_counts = {}
                    for i, char in enumerate(labels):
                        char_counts[char] = cm_matrix[i].sum() + cm_matrix[:, i].sum()
                    top_chars = sorted(char_counts.items(), key=lambda x: x[1], reverse=True)[:50]
                    top_char_set = {char for char, _ in top_chars}
                    top_indices = [i for i, char in enumerate(labels) if char in top_char_set]
                    cm_matrix = cm_matrix[np.ix_(top_indices, top_indices)]
                    labels = [labels[i] for i in top_indices]
                
                # Create visualization
                fig, ax = plt.subplots(figsize=(12, 10))
                sns.heatmap(
                    cm_matrix,
                    annot=True,
                    fmt='d',
                    cmap='Blues',
                    xticklabels=labels,
                    yticklabels=labels,
                    ax=ax,
                    cbar_kws={'label': 'Số lần'}
                )
                ax.set_xlabel('OCR Result (Dự đoán)', fontsize=12)
                ax.set_ylabel('Ground Truth (Thực tế)', fontsize=12)
                ax.set_title('Confusion Matrix - Mức Ký tự', fontsize=14, fontweight='bold')
                plt.xticks(rotation=45, ha='right')
                plt.yticks(rotation=0)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            except Exception as e:
                st.error(f"❌ Lỗi khi tạo ma trận ký tự: {e}")
        else:
            try:
                cm_matrix, labels = build_confusion_matrix_word_level(ground_truth, eval_ocr_text)
                
                # Limit labels for display
                if len(labels) > 30:
                    st.warning(f"⚠️ Có quá nhiều từ ({len(labels)}). Chỉ hiển thị top 30 từ phổ biến nhất.")
                    word_counts = {}
                    for i, word in enumerate(labels):
                        word_counts[word] = cm_matrix[i].sum() + cm_matrix[:, i].sum()
                    top_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)[:30]
                    top_word_set = {word for word, _ in top_words}
                    top_indices = [i for i, word in enumerate(labels) if word in top_word_set]
                    cm_matrix = cm_matrix[np.ix_(top_indices, top_indices)]
                    labels = [labels[i] for i in top_indices]
                
                # Create visualization
                fig, ax = plt.subplots(figsize=(14, 12))
                sns.heatmap(
                    cm_matrix,
                    annot=True,
                    fmt='d',
                    cmap='Blues',
                    xticklabels=labels,
                    yticklabels=labels,
                    ax=ax,
                    cbar_kws={'label': 'Số lần'}
                )
                ax.set_xlabel('OCR Result (Dự đoán)', fontsize=12)
                ax.set_ylabel('Ground Truth (Thực tế)', fontsize=12)
                ax.set_title('Confusion Matrix - Mức Từ', fontsize=14, fontweight='bold')
                plt.xticks(rotation=45, ha='right')
                plt.yticks(rotation=0)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            except Exception as e:
                st.error(f"❌ Lỗi khi tạo ma trận từ: {e}")
        
        # Side by side comparison
        st.markdown('<h3 class="section-header">🔍 So sánh Chi tiết</h3>', unsafe_allow_html=True)
        comp_col1, comp_col2 = st.columns(2)
        with comp_col1:
            st.markdown("### 📝 Ground Truth (Văn bản thực tế)")
            st.text_area("", value=ground_truth, height=200, label_visibility="collapsed", disabled=True, key="eval_ground_truth_comparison")
        with comp_col2:
            st.markdown("### 🤖 OCR Result (Kết quả OCR)")
            st.text_area("", value=eval_ocr_text, height=200, label_visibility="collapsed", disabled=True, key="eval_ocr_result_comparison")
    
    elif eval_ocr_text and not ground_truth:
        st.info("ℹ️ Vui lòng chọn một hồ sơ đã lưu làm Ground Truth để đánh giá mô hình.")
    elif ground_truth and not eval_ocr_text:
        st.info("ℹ️ Vui lòng tải lên ảnh/PDF mới để OCR và so sánh với Ground Truth.")
    elif not students_with_ocr:
        pass  # Already shown warning above
    else:
        st.info("ℹ️ Vui lòng chọn hồ sơ làm Ground Truth và tải lên ảnh/PDF mới để bắt đầu đánh giá.")
