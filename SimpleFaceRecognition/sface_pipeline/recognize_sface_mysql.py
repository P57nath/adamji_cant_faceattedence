# recognize_sface_mysql.py
import os, time, cv2, glob
import numpy as np
from datetime import datetime, date
from dotenv import load_dotenv

# ---- DB driver ----
try:
    import mysql.connector as _mysql_driver
    def DB_CONNECT(**cfg): return _mysql_driver.connect(**cfg)
except ImportError:
    import pymysql as _mysql_driver
    def DB_CONNECT(**cfg):
        return _mysql_driver.connect(
            host=cfg["host"], user=cfg["user"], password=cfg["password"],
            database=cfg["database"], autocommit=True, charset="utf8mb4")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

# --- ENV ---
DB_CFG = dict(
    host=os.getenv("DB_HOST", "localhost"),
    user=os.getenv("DB_USER", "facelogger"),
    password=os.getenv("DB_PASSWORD", "Prious1234"),
    database=os.getenv("DB_NAME", "facelog"),
)

W = int(os.getenv("WIDTH", "640"))
H = int(os.getenv("HEIGHT", "480"))
FPS = int(os.getenv("FRAMERATE", "30"))
MIRROR = int(os.getenv("MIRROR", "0")) == 1

# THRESH reuse: if >1 assume percentage; else 0..1
raw_thr = float(os.getenv("THRESH", "0.60"))
SIM_THRESH = raw_thr / 100.0 if raw_thr > 1.0 else raw_thr

MODELS_DIR = os.path.join(BASE_DIR, "models")
EMB_DIR    = os.path.join(BASE_DIR, "embeddings")
YUNET_PATH = os.path.join(MODELS_DIR, "yunet.onnx")
SFACE_PATH = os.path.join(MODELS_DIR, "sface.onnx")

def ensure_table(conn):
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS daily_best (
      id INT AUTO_INCREMENT PRIMARY KEY,
      person_name VARCHAR(100) NOT NULL,
      day_date DATE NOT NULL,
      best_score TINYINT UNSIGNED NOT NULL,
      best_at DATETIME NOT NULL,
      snapshot_path VARCHAR(255) DEFAULT NULL,
      UNIQUE KEY uniq_person_day (person_name, day_date)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    """)
    cur.close()

def ensure_attendance_sheet(conn):
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS attendenceSheet (
      id INT AUTO_INCREMENT PRIMARY KEY,
      student_id   VARCHAR(32)  NOT NULL,
      student_name VARCHAR(100) NOT NULL,
      day_date     DATE         NOT NULL,
      time_in      DATETIME     NOT NULL,
      UNIQUE KEY uniq_student_day (student_id, day_date)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    """)
    cur.close()

def upsert_attendance_once_per_day(conn, student_id, student_name, ts):
    day_date = ts.date()
    ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")
    sql = """
    INSERT INTO attendenceSheet (student_id, student_name, day_date, time_in)
    VALUES (%s, %s, %s, %s)
    ON DUPLICATE KEY UPDATE
      time_in = LEAST(time_in, VALUES(time_in)),
      student_name = VALUES(student_name);
    """
    cur = conn.cursor()
    cur.execute(sql, (student_id, student_name, day_date, ts_str))
    cur.close()

def upsert_best(conn, person_name, day_date, score, ts, snapshot_path):
    sql = """
    INSERT INTO daily_best (person_name, day_date, best_score, best_at, snapshot_path)
    VALUES (%s, %s, %s, %s, %s)
    ON DUPLICATE KEY UPDATE
      best_at = IF(VALUES(best_score) > best_score, VALUES(best_at), best_at),
      snapshot_path = IF(VALUES(best_score) > best_score, VALUES(snapshot_path), snapshot_path),
      best_score = GREATEST(best_score, VALUES(best_score));
    """
    cur = conn.cursor()
    cur.execute(sql, (person_name, day_date, int(score), ts, snapshot_path))
    cur.close()

def load_all_embeddings():
    """Return dict sid->(embeddings[N,D], normalized), and a sid->name map from folder names if available."""
    emb_map = {}
    name_map = {}
    for p in glob.glob(os.path.join(EMB_DIR, "*.npy")):
        sid = os.path.splitext(os.path.basename(p))[0]
        arr = np.load(p)  # [N, D]
        # normalize rows
        norm = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9)
        emb_map[sid] = norm
    # optional name mapping via dataset folder names like Name_ID
    ds_dir = os.path.join(BASE_DIR, "dataset")
    if os.path.isdir(ds_dir):
        for d in os.listdir(ds_dir):
            if "_" in d:
                name_part, sid_part = d.rsplit("_", 1)
                name_map[sid_part] = name_part.replace("_"," ")
    return emb_map, name_map

def best_match(emb, emb_map):
    """emb is normalized [D]; emb_map is dict sid-> [N,D] normalized.
       returns (sid, max_sim)"""
    best_sid, best_sim = None, -1.0
    for sid, mat in emb_map.items():
        # cosine: dot with all, take max
        sims = mat @ emb
        m = float(np.max(sims))
        if m > best_sim:
            best_sim, best_sid = m, sid
    return best_sid, best_sim

def main():
    assert os.path.isfile(YUNET_PATH) and os.path.isfile(SFACE_PATH), "Missing models in ./models"

    # Models
    detector = cv2.FaceDetectorYN_create(YUNET_PATH, "", (W, H), 0.6, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF_create(SFACE_PATH, "")

    # Embeddings (RAM)
    emb_map, name_map = load_all_embeddings()
    if not emb_map:
        raise SystemExit("No embeddings found. Run register_sface.py first.")

    # Camera
    PIPELINE = (
        f"libcamerasrc ! video/x-raw,width={W},height={H},framerate={FPS}/1,format=RGB ! "
        "videoconvert ! video/x-raw,format=BGR ! "
        "appsink drop=true sync=false max-buffers=1"
    )
    cap = cv2.VideoCapture(PIPELINE, cv2.CAP_GSTREAMER)
    assert cap.isOpened(), "Camera not available"

    # DB
    conn = DB_CONNECT(**DB_CFG)
    try: conn.autocommit = True
    except: pass
    ensure_table(conn)
    ensure_attendance_sheet(conn)

    # UI
    cv2.namedWindow("Attendance", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Attendance", W, H)
    fullscreen = False
    print("Controls: q=quit  f=fullscreen")

    best_today = {}
    marked_today = set()
    current_day = date.today()
    banner_until, banner_text = 0.0, ""
    last_mark_time = {}  # sid -> last time marked (debounce)

    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.01); continue
        if MIRROR:
            frame = cv2.flip(frame, 1)

        # day rollover
        today = date.today()
        if today != current_day:
            best_today.clear()
            marked_today.clear()
            current_day = today

        detector.setInputSize((frame.shape[1], frame.shape[0]))
        faces = detector.detect(frame)[1]
        if faces is not None and len(faces) > 0:
            # sort largest first for cleaner UI
            faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
            for f in faces[:1]:  # only process the largest face
                x, y, w, h = map(int, f[:4])
                x, y = max(0, x), max(0, y)
                x2, y2 = min(frame.shape[1], x+w), min(frame.shape[0], y+h)

                aligned = recognizer.alignCrop(frame, f)
                feat = recognizer.feature(aligned)
                feat = feat / (np.linalg.norm(feat) + 1e-9)  # normalize
                sid, sim = best_match(feat, emb_map)

                ok_recog = (sid is not None and sim >= SIM_THRESH)
                name = name_map.get(sid, sid) if ok_recog else "Unknown"

                color = (0,255,0) if ok_recog else (0,0,255)
                cv2.rectangle(frame, (x,y), (x2,y2), color, 2)
                cv2.putText(frame, f"{name}  sim={sim:.2f}",
                            (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                if ok_recog:
                    # --- Debounce: ignore same SID for 4 seconds ---
                    now = time.time()
                    if (now - last_mark_time.get(sid, 0)) < 4.0:
                        break
                    last_mark_time[sid] = now

                    # student display name
                    student_name = name
                    student_id   = sid

                    # attendance once/day
                    ts = datetime.now()
                    try:
                        upsert_attendance_once_per_day(conn, student_id, student_name, ts)
                        marked_today.add(student_id)
                        banner_until = time.time() + 2.0
                        banner_text  = f"RECOGNIZED: {student_name} ({student_id})"
                        print(f"[ATT] {student_name} ({student_id}) {ts.date()} {ts.strftime('%H:%M:%S')} -> recorded")
                    except Exception as e:
                        print("[ATT] insert failed:", e)
                        try: conn.close()
                        except: pass
                        conn = DB_CONNECT(**DB_CFG)
                        try: conn.autocommit = True
                        except: pass
                        ensure_table(conn)
                        ensure_attendance_sheet(conn)

                    # daily_best (optional with 0..100 score derived from sim)
                    score100 = int(sim * 100)
                    prev = best_today.get(student_name, -1)
                    if score100 > prev:
                        best_today[student_name] = score100
                        try:
                            upsert_best(conn, student_name, today, score100, ts.strftime("%Y-%m-%d %H:%M:%S"), None)
                        except Exception as e:
                            print("[DB] upsert failed:", e)
                break  # only the largest face this frame

        # Banner overlay
        if time.time() < banner_until:
            overlay = frame.copy()
            h_img, w_img = frame.shape[:2]
            bar_h = 80
            cv2.rectangle(overlay, (0, h_img - bar_h), (w_img, h_img), (0, 200, 0), -1)
            frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
            cv2.putText(frame, banner_text, (20, h_img - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(frame, f"SIM_THR={SIM_THRESH:.2f}", (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.imshow("Attendance", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'): break
        if k == ord('f'):
            fullscreen = not fullscreen
            cv2.setWindowProperty("Attendance", cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)

    cap.release()
    cv2.destroyAllWindows()
    try:
        conn.close()
    except: pass

if __name__ == "__main__":
    main()
