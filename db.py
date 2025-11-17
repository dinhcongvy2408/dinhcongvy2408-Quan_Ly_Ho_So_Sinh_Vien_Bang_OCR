import sqlite3
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List, Tuple, Optional

DB_PATH = "data.db"

# Vietnam timezone (UTC+7)
VIETNAM_TZ = timezone(timedelta(hours=7))


def _get_vietnam_time() -> str:
    """Get current time in Vietnam timezone as ISO format string."""
    return datetime.now(VIETNAM_TZ).strftime("%Y-%m-%d %H:%M:%S")


def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _to_float(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        value = value.replace(",", ".")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def init_db():
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT UNIQUE,
            full_name TEXT,
            dob TEXT,
            major TEXT,
            gpa REAL,
            raw_ocr TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    # Ensure legacy databases have required columns/indexes
    cur.execute("PRAGMA table_info(students)")
    existing_cols = {row[1] for row in cur.fetchall()}
    required_columns = {
        "student_id": "TEXT",
        "full_name": "TEXT",
        "dob": "TEXT",
        "major": "TEXT",
        "gpa": "REAL",
        "raw_ocr": "TEXT",
        "course_details": "TEXT",
        "created_at": "DATETIME DEFAULT CURRENT_TIMESTAMP",
    }
    for col, col_def in required_columns.items():
        if col not in existing_cols:
            cur.execute(f"ALTER TABLE students ADD COLUMN {col} {col_def}")

    # Ensure legacy DBs with NOT NULL student_code column remain compatible
    if "student_code" not in existing_cols:
        cur.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_students_student_id
            ON students(student_id)
            """
        )
    conn.commit()
    conn.close()


def upsert_student(record: Dict[str, Any]) -> Tuple[bool, str]:
    try:
        conn = _get_conn()
        cur = conn.cursor()
        # Detect optional legacy columns
        cur.execute("PRAGMA table_info(students)")
        cols = {row[1] for row in cur.fetchall()}
        has_student_code = "student_code" in cols
        has_course_details = "course_details" in cols
        student_code_value = (
            record.get("student_id")
            or record.get("student_code")
            or record.get("full_name")
            or ""
        )
        if has_student_code and not student_code_value:
            student_code_value = record.get("student_id") or ""
        course_details_value = record.get("course_details")

        # Try update
        if has_student_code:
            columns_set = [
                "student_code = ?",
                "full_name = ?",
                "dob = ?",
                "major = ?",
                "gpa = ?",
                "raw_ocr = ?",
            ]
            params = [
                student_code_value,
                record.get("full_name"),
                record.get("dob"),
                record.get("major"),
                _to_float(record.get("gpa")),
                record.get("raw_ocr"),
            ]
            if has_course_details:
                columns_set.append("course_details = ?")
                params.append(course_details_value)
            params.extend([record.get("student_id"), student_code_value])
            cur.execute(
                """
                UPDATE students
                SET {columns}
                WHERE student_id = ? OR student_code = ?
                """.format(
                    columns=", ".join(columns_set)
                ),
                params,
            )
        else:
            columns_set = [
                "full_name = ?",
                "dob = ?",
                "major = ?",
                "gpa = ?",
                "raw_ocr = ?",
            ]
            params = [
                record.get("full_name"),
                record.get("dob"),
                record.get("major"),
                _to_float(record.get("gpa")),
                record.get("raw_ocr"),
            ]
            if has_course_details:
                columns_set.append("course_details = ?")
                params.append(course_details_value)
            params.append(record.get("student_id"))
            cur.execute(
                """
                UPDATE students
                SET {columns}
                WHERE student_id = ?
                """.format(
                    columns=", ".join(columns_set)
                ),
                params,
            )
        if cur.rowcount == 0:
            insert_columns = [
                "student_id",
                "full_name",
                "dob",
                "major",
                "gpa",
                "raw_ocr",
            ]
            insert_values = [
                record.get("student_id"),
                record.get("full_name"),
                record.get("dob"),
                record.get("major"),
                _to_float(record.get("gpa")),
                record.get("raw_ocr"),
            ]
            if has_student_code:
                insert_columns.insert(0, "student_code")
                insert_values.insert(0, student_code_value)
            if has_course_details:
                insert_columns.append("course_details")
                insert_values.append(course_details_value)
            
            # Add created_at with Vietnam timezone
            insert_columns.append("created_at")
            insert_values.append(_get_vietnam_time())

            placeholders = ",".join(["?"] * len(insert_columns))
            columns = ",".join(insert_columns)
            cur.execute(
                f"INSERT INTO students ({columns}) VALUES ({placeholders})",
                insert_values,
            )
        conn.commit()
        conn.close()
        return True, ""
    except Exception as e:
        return False, str(e)


def list_students(query: str | None = None) -> List[Dict[str, Any]]:
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(students)")
    cols = {row[1] for row in cur.fetchall()}
    has_student_code = "student_code" in cols
    # Build select clause dynamically so legacy DBs work
    if has_student_code:
        select_id = "COALESCE(student_id, student_code) AS student_id"
    else:
        select_id = "student_id"
    if query:
        like = f"%{query}%"
        cur.execute(
            """
            SELECT {select_id}, full_name, dob, major, gpa, created_at
            FROM students
            WHERE ({id_filter}) OR full_name LIKE ?
            ORDER BY created_at DESC
            """.format(
                select_id=select_id,
                id_filter="student_id LIKE ? OR student_code LIKE ?" if has_student_code else "student_id LIKE ?",
            ),
            (like, like) if not has_student_code else (like, like, like),
        )
    else:
        cur.execute(
            """
            SELECT {select_id}, full_name, dob, major, gpa, created_at
            FROM students
            ORDER BY created_at DESC
            """.format(
                select_id=select_id
            )
        )
    rows = []
    for r in cur.fetchall():
        row_dict = dict(r)
        # Format created_at for better display
        if row_dict.get("created_at"):
            try:
                # Try to parse and format the datetime
                dt = datetime.strptime(row_dict["created_at"], "%Y-%m-%d %H:%M:%S")
                # Format as Vietnamese style: dd/mm/yyyy HH:MM:SS
                row_dict["created_at"] = dt.strftime("%d/%m/%Y %H:%M:%S")
            except (ValueError, TypeError):
                # If parsing fails, keep original value
                pass
        rows.append(row_dict)
    conn.close()
    return rows


def get_student_by_id(student_id: str) -> Optional[Dict[str, Any]]:
    """Lấy thông tin chi tiết của một sinh viên bao gồm raw_ocr."""
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(students)")
    cols = {row[1] for row in cur.fetchall()}
    has_student_code = "student_code" in cols
    
    if has_student_code:
        cur.execute(
            """
            SELECT student_id, full_name, dob, major, gpa, raw_ocr, course_details, created_at
            FROM students
            WHERE student_id = ? OR student_code = ?
            LIMIT 1
            """,
            (student_id, student_id)
        )
    else:
        cur.execute(
            """
            SELECT student_id, full_name, dob, major, gpa, raw_ocr, course_details, created_at
            FROM students
            WHERE student_id = ?
            LIMIT 1
            """,
            (student_id,)
        )
    
    row = cur.fetchone()
    conn.close()
    
    if row:
        return dict(row)
    return None


def get_all_students_with_ocr() -> List[Dict[str, Any]]:
    """Lấy danh sách tất cả sinh viên có raw_ocr để làm Ground Truth."""
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT student_id, full_name, raw_ocr, created_at
        FROM students
        WHERE raw_ocr IS NOT NULL AND raw_ocr != ''
        ORDER BY created_at DESC
        """
    )
    rows = []
    for r in cur.fetchall():
        row_dict = dict(r)
        if row_dict.get("created_at"):
            try:
                dt = datetime.strptime(row_dict["created_at"], "%Y-%m-%d %H:%M:%S")
                row_dict["created_at"] = dt.strftime("%d/%m/%Y %H:%M:%S")
            except (ValueError, TypeError):
                pass
        rows.append(row_dict)
    conn.close()
    return rows


# Initialize database on import
init_db()