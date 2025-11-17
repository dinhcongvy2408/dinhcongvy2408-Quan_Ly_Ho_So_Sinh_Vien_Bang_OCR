import io
import os
import re
import shutil
from typing import Tuple, Optional, Dict, Any, List

from PIL import Image
import pytesseract
import pypdfium2 as pdfium


def get_tesseract_config() -> Dict[str, Any]:
    """Return detected tesseract settings and available languages.

    Also auto-load local `vie.traineddata` bundled with the project if present.
    """
    tesseract_cmd = os.environ.get("TESSERACT_PATH")
    if not tesseract_cmd:
        # Common Windows install path
        win_path = r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
        if os.path.exists(win_path):
            tesseract_cmd = win_path

    if tesseract_cmd and os.path.exists(tesseract_cmd):
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    # Try use local tessdata (auto-create if we find vie.traineddata in project root)
    root = os.path.dirname(os.path.abspath(__file__))
    local_tessdata = os.path.join(root, "tessdata")
    local_vie_src = os.path.join(root, "vie.traineddata")
    local_vie_dst = os.path.join(local_tessdata, "vie.traineddata")
    try:
        if os.path.exists(local_vie_src):
            os.makedirs(local_tessdata, exist_ok=True)
            if not os.path.exists(local_vie_dst):
                shutil.copy2(local_vie_src, local_vie_dst)
    except Exception:
        # Non-fatal; we'll still try system tessdata
        pass

    tessdata_prefix = os.environ.get("TESSDATA_PREFIX")
    default_tessdata = r"C:\\Program Files\\Tesseract-OCR\\tessdata"

    # Always prefer bundled tessdata if present
    if os.path.isdir(local_tessdata):
        os.environ["TESSDATA_PREFIX"] = local_tessdata
        tessdata_prefix = local_tessdata
    elif os.path.exists(default_tessdata):
        os.environ["TESSDATA_PREFIX"] = default_tessdata
        tessdata_prefix = default_tessdata
    elif not tessdata_prefix:
        tessdata_prefix = None

    # Determine available languages robustly
    available: list[str] = []
    try:
        available = pytesseract.get_languages(config="")
    except Exception:
        available = []
    # If pytesseract failed to list, fallback to scanning local tessdata files
    if not available and os.path.isdir(local_tessdata):
        try:
            available = [
                os.path.splitext(f)[0]
                for f in os.listdir(local_tessdata)
                if f.endswith(".traineddata")
            ]
        except Exception:
            pass

    return {
        "tesseract_cmd": tesseract_cmd,
        "tessdata_prefix": tessdata_prefix,
        "available_langs": available,
        "local_tessdata": local_tessdata if os.path.isdir(local_tessdata) else None,
    }


def _choose_lang(conf: Dict[str, Any]) -> str:
    available = conf.get("available_langs") or []
    local_tessdata = conf.get("local_tessdata")
    has_vie = "vie" in available
    has_eng = "eng" in available
    if has_vie and has_eng:
        return "vie+eng"
    if has_vie:
        return "vie"
    # If neither detected, prefer Vietnamese if we bundled it locally
    if local_tessdata and os.path.exists(os.path.join(local_tessdata, "vie.traineddata")):
        return "vie"
    if has_eng:
        return "eng"
    return "eng"


def _pdf_to_image_bytes(pdf_bytes: bytes) -> bytes:
    """Render first page of PDF to PNG bytes."""
    pdf = pdfium.PdfDocument(io.BytesIO(pdf_bytes))
    if len(pdf) == 0:
        raise ValueError("PDF không có trang")
    page = pdf[0]
    bitmap = page.render_topil(scale=2.0)
    buf = io.BytesIO()
    bitmap.save(buf, format="PNG")
    return buf.getvalue()


def extract_text_and_preview(file_bytes: bytes, filename: str) -> Tuple[Optional[str], Optional[bytes], Optional[str]]:
    """Return (ocr_text, preview_png_bytes, lang_used)."""
    conf = get_tesseract_config()
    lang = _choose_lang(conf)

    name_lower = filename.lower()
    is_pdf = name_lower.endswith(".pdf")

    if is_pdf:
        preview_bytes = _pdf_to_image_bytes(file_bytes)
        img = Image.open(io.BytesIO(preview_bytes)).convert("L")
    else:
        img = Image.open(io.BytesIO(file_bytes)).convert("L")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        preview_bytes = buf.getvalue()

    # Basic OCR config: PSM 6 good for block text
    # Build common config and language fallbacks
    tess_conf = "--psm 6"
    local_tessdata = conf.get("local_tessdata")

    # Try primary language first, then graceful fallbacks: vie -> eng
    try_langs = []
    if lang:
        try_langs.append(lang)
    # Ensure 'vie' is attempted if we bundled it
    if (
        "vie" not in try_langs
        and local_tessdata
        and os.path.exists(os.path.join(local_tessdata, "vie.traineddata"))
    ):
        try_langs.append("vie")
    # As a last resort, try English
    if (
        "eng" not in try_langs
        and (
            ("eng" in (conf.get("available_langs") or []))
            or (
                local_tessdata
                and os.path.exists(os.path.join(local_tessdata, "eng.traineddata"))
            )
        )
    ):
        try_langs.append("eng")

    # Filter out duplicates while preserving order
    seen = set()
    filtered_langs = []
    for l in try_langs:
        if l and l not in seen:
            seen.add(l)
            filtered_langs.append(l)
    try_langs = filtered_langs or ["eng"]

    text = None
    used_lang = None
    last_err = None
    for attempt_lang in try_langs:
        # Skip languages that clearly don't exist in tessdata
        if (
            local_tessdata
            and not os.path.exists(os.path.join(local_tessdata, f"{attempt_lang}.traineddata"))
            and attempt_lang not in (conf.get("available_langs") or [])
        ):
            continue
        try:
            text = pytesseract.image_to_string(img, lang=attempt_lang, config=tess_conf)
            used_lang = attempt_lang
            break
        except Exception as e:
            last_err = e
            continue
    if text is None:
        # Re-raise the last error if all attempts failed
        if last_err is not None:
            raise last_err  # noqa: B904
        raise RuntimeError(
            "Không tìm thấy dữ liệu ngôn ngữ Tesseract nào. Vui lòng bổ sung vie.traineddata hoặc cấu hình TESSDATA_PREFIX."
        )
    lang = used_lang

    return text, preview_bytes, lang


def parse_transcript_text(text: str) -> Dict[str, Optional[str]]:
    """Extract key fields from transcript text using regex heuristics.

    Returns keys: full_name, student_id, dob, major, gpa
    """
    def find(pattern: str, flags=0) -> Optional[str]:
        m = re.search(pattern, text, flags)
        return m.group(1).strip() if m else None

    # Common Vietnamese labels
    full_name = (
        find(r"Ho\s+ten\s*[:：]?\s*(.+)", flags=re.IGNORECASE)
        or find(r"H[oô] tên\s*[:：]?\s*(.+)", flags=re.IGNORECASE)
        or find(r"H[oô] và tên\s*[:：]?\s*(.+)", flags=re.IGNORECASE)
        or find(r"Tên\s*[:：]?\s*(.+)", flags=re.IGNORECASE)
        or find(r"Ten\s*[:：]?\s*(.+)", flags=re.IGNORECASE)
    )
    student_id = (
        find(r"MSSV\s*[:：]?\s*(\w+)")
        or find(r"M[aã] sinh viên\s*[:：]?\s*(\w+)")
        or find(r"Ma\s*sinh\s*vien\s*[:：]?\s*(\w+)", flags=re.IGNORECASE)
        or find(r"Student\s*ID\s*[:：]?\s*(\w+)")
    )
    dob = (
        find(r"Ng[aà]y sinh\s*[:：]?\s*(\d{1,2}[./-]\d{1,2}[./-]\d{2,4})")
        or find(r"Date of birth\s*[:：]?\s*(\d{1,2}[./-]\d{1,2}[./-]\d{2,4})")
    )
    major = (
        find(r"Ng[aà]nh\s*[:：]?\s*(.+)")
        or find(r"Chuy[eê]n ng[aà]nh\s*[:：]?\s*(.+)")
        or find(r"Major\s*[:：]?\s*(.+)")
    )

    # GPA can be on lines like "GPA: 3.21" or "Điểm trung bình tích lũy: 3,21"
    gpa = (
        find(r"GPA\s*[:：]?\s*([0-9]+[\.,][0-9]+)")
        or find(r"[ĐD]i[eê]m\s+trung\s+b[ii]nh.*?[:：]?\s*([0-9]+[\.,][0-9]+)")
    )
    if gpa:
        gpa = gpa.replace(",", ".")

    # Parse course rows (code, name, credits, score, letter grade)
    courses: List[Dict[str, Optional[str]]] = []
    normalized_lines = [
        re.sub(r"\s+", " ", line.strip())
        for line in text.splitlines()
        if line.strip()
    ]
    course_pattern = re.compile(
        r"^([A-Za-z0-9]{2,})\s+(.+?)\s+(\d{1,2})\s+([0-9]+(?:[.,][0-9]+)?)\s+([A-F][+\-]?)$",
        re.IGNORECASE,
    )
    for line in normalized_lines:
        match = course_pattern.match(line)
        course_dict: Dict[str, Any] = {}
        if match:
            course_dict = {
                "course_code": match.group(1).upper(),
                "course_name": match.group(2).strip(),
                "credits": match.group(3),
                "score": match.group(4).replace(",", "."),
                "letter_grade": match.group(5).upper(),
            }
        else:
            # Fallback heuristic parsing
            tokens = line.split()
            if len(tokens) >= 4:
                letter_candidate = None
                score_candidate = None
                credit_candidate = None
                end_idx = len(tokens)

                # Find letter grade from the end
                for idx in range(len(tokens) - 1, -1, -1):
                    candidate = tokens[idx].upper()
                    if re.fullmatch(r"[A-F][+\-]?", candidate):
                        letter_candidate = candidate
                        end_idx = idx
                        break

                if letter_candidate:
                    # Find numeric score before letter grade
                    for idx in range(end_idx - 1, -1, -1):
                        candidate = tokens[idx].replace(",", ".")
                        if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", candidate):
                            score_candidate = candidate
                            end_idx = idx
                            break

                if score_candidate:
                    # Find credit value (integer)
                    for idx in range(end_idx - 1, -1, -1):
                        candidate = tokens[idx]
                        if candidate.isdigit():
                            credit_candidate = candidate
                            end_idx = idx
                            break

                if (
                    letter_candidate
                    and score_candidate
                    and credit_candidate
                    and end_idx > 1
                ):
                    course_code = tokens[0].upper()
                    course_name = " ".join(tokens[1:end_idx]).strip()
                    course_dict = {
                        "course_code": course_code,
                        "course_name": course_name,
                        "credits": credit_candidate,
                        "score": score_candidate,
                        "letter_grade": letter_candidate,
                    }
        if course_dict:
            # Normalize numeric types
            credits_val: Optional[int] = None
            try:
                credits_val = int(course_dict.get("credits")) if course_dict.get("credits") else None
            except (TypeError, ValueError):
                credits_val = None
            score_val: Optional[float] = None
            try:
                score_val = float(str(course_dict.get("score")).replace(",", "."))
            except (TypeError, ValueError):
                score_val = None
            courses.append(
                {
                    "course_code": course_dict.get("course_code"),
                    "course_name": course_dict.get("course_name"),
                    "credits": credits_val,
                    "score": score_val,
                    "letter_grade": course_dict.get("letter_grade"),
                }
            )

    return {
        "full_name": full_name,
        "student_id": student_id,
        "dob": dob,
        "major": major,
        "gpa": gpa,
        "courses": courses,
    }
