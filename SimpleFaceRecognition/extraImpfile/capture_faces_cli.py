# capture_faces_cli.py
import os, re, time, cv2, argparse
from dotenv import load_dotenv

# ---------- Load .env (DB + camera defaults) ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_USER = os.getenv("DB_USER", "facelogger")
DB_PASSWORD = os.getenv("DB_PASSWORD", "Prious1234")
DB_NAME = os.getenv("DB_NAME", "facelog")

W = int(os.getenv("WIDTH", "640"))
H = int(os.getenv("HEIGHT", "480"))
FPS = int(os.getenv("FRAMERATE", "30"))

CASCADE_PATH = os.path.join(BASE_DIR, "cascades", "haarcascade_frontalface_default.xml")
DATASET_ROOT = os.path.join(BASE_DIR, "dataset")
os.makedirs(DATASET_ROOT, exist_ok=True)

# ---------- DB driver (mysql-connector or PyMySQL) ----------
try:
    import mysql.connector as _mysql_driver
    def DB_CONNECT(**cfg): return _mysql_driver.connect(**cfg)
except ImportError:
    import pymysql as _mysql_driver
    def DB_CONNECT(**cfg):
        return _mysql_driver.connect(
            host=cfg["host"], user=cfg["user"], password=cfg["password"],
            database=cfg["database"], autocommit=True, charset="utf8mb4")
# ------------------------------------------------------------

def ensure_students_table(conn):
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS students (
      student_id VARCHAR(32) PRIMARY KEY,
      name       VARCHAR(100) NOT NULL,
      class      VARCHAR(50)  NULL,
      roll       VARCHAR(50)  NULL,
      created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    """)
    cur.close()

def upsert_student(conn, student_id, name, sclass, roll):
    sql = """
    INSERT INTO students (student_id, name, class, roll)
    VALUES (%s, %s, %s, %s)
    ON DUPLICATE KEY UPDATE
      name=VALUES(name), class=VALUES(class), roll=VALUES(roll)
    """
    cur = conn.cursor()
    cur.execute(sql, (student_id, name, sclass or None, roll or None))
    cur.close()

def safe_dirname(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^A-Za-z0-9_\-.]", "", s)
    return s

def biggest_face(faces):
    # Return the face with the largest area
    if len(faces) == 0:
        return None
    return max(faces, key=lambda r: r[2]*r[3])

def main():
    p = argparse.ArgumentParser("Fast face capture (no GUI)")
    p.add_argument("--name",      required=False, default="John Doe", help="Student name")
    p.add_argument("--id",        required=False, default="000000",   help="Student ID (primary key)")
    p.add_argument("--class",     dest="sclass",  default="",         help="Class (optional)")
    p.add_argument("--roll",      default="",                        help="Roll (optional)")
    p.add_argument("--count",     type=int, default=60,               help="Target number of samples")
    p.add_argument("--mirror",    type=int, default=int(os.getenv("MIRROR", "0")),
                                  help="Mirror preview/crop horizontally (0/1)")
    p.add_argument("--show",      type=int, default=1,                help="Show a small preview window (0/1)")
    args = p.parse_args()

    name  = args.name.strip()
    sid   = args.id.strip()
    scls  = args.sclass.strip()
    srol  = args.roll.strip()
    target = max(1, args.count)
    mirror = bool(args.mirror)
    show_preview = bool(args.show)

    if not name or not sid:
        raise SystemExit("Please provide --name and --id")

    # Prepare dataset folder
    folder_name = safe_dirname(f"{name}_{sid}")
    person_dir = os.path.join(DATASET_ROOT, folder_name)
    os.makedirs(person_dir, exist_ok=True)

    # Upsert into DB (best-effort)
    conn = None
    try:
        conn = DB_CONNECT(host=DB_HOST, user=DB_USER, password=DB_PASSWORD, database=DB_NAME)
        try: conn.autocommit = True
        except: pass
        ensure_students_table(conn)
        upsert_student(conn, sid, name, scls, srol)
        print(f"[DB] Upserted student: {name} ({sid})")
    except Exception as e:
        print(f"[DB] Warning: continuing without DB ({e})")

    # Cascade
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    assert not face_cascade.empty(), f"Cannot load Haar cascade at: {CASCADE_PATH}"

    # Camera pipeline: BGR direct (no color shift)
    PIPELINE = (
        f"libcamerasrc ! "
        f"video/x-raw,width={W},height={H},framerate={FPS}/1,format=RGB ! "
        "videoconvert ! video/x-raw,format=BGR ! "
        "appsink drop=true sync=false"
    )
    cap = cv2.VideoCapture(PIPELINE, cv2.CAP_GSTREAMER)
    assert cap.isOpened(), "Camera not available"

    if show_preview:
        cv2.namedWindow("Capture", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Capture", W, H)

    print(f"Capturing {target} face samples for {name} ({sid}). Press 'q' to quit.")

    saved = 0
    while saved < target:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.01)
            continue

        if mirror:
            frame = cv2.flip(frame, 1)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(80,80))

        bf = biggest_face(faces)  # choose largest face (reduces dup/partial)
        if bf is not None:
            x, y, w, h = bf
            # Draw small box for visual feedback (optional)
            if show_preview:
                cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

            face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
            fname = os.path.join(person_dir, f"{folder_name}_{saved:03d}.png")
            cv2.imwrite(fname, face)
            saved += 1

            if show_preview:
                cv2.putText(frame, f"Saved {saved}/{target}",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        if show_preview:
            cv2.imshow("Capture", frame)
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                break

    cap.release()
    if show_preview:
        cv2.destroyAllWindows()

    if conn:
        try: conn.close()
        except: pass

    print(f"✅ Done. Saved {saved} images to: {person_dir}")

if __name__ == "__main__":
    main()
