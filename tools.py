import csv
import os

def get_db_path():
    env_path = os.environ.get("DB_FILE_PATH")
    if env_path and os.path.exists(env_path):
        return env_path
    
    # Auto-detect any csv in current directory to avoid hardcoding
    base_dir = os.path.dirname(__file__) or "."
    for file in os.listdir(base_dir):
        if file.endswith(".csv"):
            return os.path.join(base_dir, file)
    
    return os.path.join(base_dir, "database.csv")

DB_PATH = get_db_path()
_fieldnames = []

def _load():
    global _fieldnames
    db = {}
    if not os.path.exists(DB_PATH):
        return db
    with open(DB_PATH, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames:
            _fieldnames = list(reader.fieldnames)
            
        id_col = _fieldnames[0] if _fieldnames else None
        
        for row in reader:
            if not id_col:
                break
            student = row.get(id_col, "")
            if not student:
                continue
            db[student] = {}
            for key, val in row.items():
                if key != id_col and val != "":
                    try:
                        db[student][key] = float(val) if '.' in val else int(val)
                    except ValueError:
                        db[student][key] = val
    return db

def _save(db):
    if not db:
        return
    global _fieldnames
    id_col = _fieldnames[0] if _fieldnames else "Student"
    
    # Gather any potentially new fields added during runtime
    current_fields = list(_fieldnames)
    for data in db.values():
        for k in data.keys():
            if k not in current_fields and k != id_col:
                current_fields.append(k)
    
    with open(DB_PATH, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=current_fields)
        writer.writeheader()
        for student, data in db.items():
            row = {id_col: student}
            for k, v in data.items():
                row[k] = v
            writer.writerow(row)


def _find_student(db, name):
    """Case-insensitive student lookup."""
    for key in db:
        if key.lower() == name.strip().lower():
            return key
    return None


# ── Tool functions ────────────────────────────────────────────────────────────

def get_score(student_name: str, cin: str) -> dict:
    db = _load()
    key = _find_student(db, student_name)
    if not key:
        return {"error": f"Student '{student_name}' not found."}
    
    if (cin and not str(db[key].get("CIN", "")) == str(cin)):
        return {"error": f"CIN does not match for student '{student_name}'."}
    return {"student": key, "scores": db[key]}

def get_subject_score(student_name: str, cin: str, subject: str) -> dict:
    db = _load()
    key = _find_student(db, student_name)

    if not key:
        return {"error": f"Student '{student_name}' not found."}

    if (cin and str(db[key].get("CIN", "")) != str(cin)):
        return {"error": f"CIN does not match for student '{student_name}'."}

    subject = subject.lower().strip()

    # chercher la matière (case-insensitive)
    for k, v in db[key].items():
        if k.lower() == subject:
            return {
                "student": key,
                "subject": k,
                "score": v
            }

    return {"error": f"Subject '{subject}' not found for student '{student_name}'."}

# ── Tool registry ─────────────────────────────────────────────────────────────

TOOL_FUNCTIONS = {
    "get_user_scores": get_score,
    "get_subject_score": get_subject_score,
}
    

# JSON schema definitions sent to Gemini
TOOL_DECLARATIONS = [
    {
        "name": "get_user_scores",
        "description": "Get all subject scores for a specific student.",
        "parameters": {
            "type": "object",
            "properties": {
                "student_name": {"type": "string", "description": "Full name of the student."},
                "cin":      {"type": "string", "description": "The student's CIN."},
            },
            "required": ["student_name", "cin"],
        }
    },
    {
        "name": "get_subject_score",
        "description": "Get the score of a specific subject for a student.",
        "parameters": {
            "type": "object",
            "properties": {
                "student_name": {
                    "type": "string",
                    "description": "Full name of the student."
                },
                "cin": {
                    "type": "string",
                    "description": "Student CIN."
                },
                "subject": {
                    "type": "string",
                    "description": "Name of the subject (e.g. Math, Physics, English)."
                }
            },
            "required": ["student_name", "cin", "subject"]
        }
    }
    
    
]
