# register_sface.py
# Registration for YuNet + SFace using the same camera pipeline as your capture_faces:
#   libcamerasrc ! video/x-raw,format=RGB,width=...,height=...,framerate=... ! videoconvert ! appsink
#
# Captures ~N quality frames, computes SFace embeddings, saves to embeddings/<student_id>.npy,
# and upserts the student into the MySQL 'students' table. Optional preview.

import os, time, argparse
import numpy as np
import cv2
from dotenv import load_dotenv

# ---- DB driver (mysql-connector or PyMySQL) ----
try:
    import mysql.connector as _mysql_driver
    def DB_CONNECT(**cfg): return _mysql_driver.connect(**cfg)
except ImportError:
    import pymysql as _mysql_driver
    def DB_CONNECT(**cfg):
        return _mysql_driver.connect(
            host=cfg["host"], user=cfg["user"], password=cfg["password"],
            database=cfg["database"], autocommit=True, charset="utf8mb4")
# ------------------------------------------------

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

# --- Paths ---
MODELS_DIR = os.path.join(BASE_DIR, "models")
EMB_DIR    = os.path.join(BASE_DIR, "embeddings")
DATASET_DIR= os.path.join(BASE_DIR, "dataset")  # optional audit images
os.makedirs(EMB_DIR, exist_ok=True)
os.makedirs(DATASET_DIR, exist_ok=True)

YUNET_PATH = os.path.join(MODELS_DIR, "yunet.onnx")
SFACE_PATH = os.path.join(MODELS_DIR, "sface.onnx")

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

def sharpness_score(gray_roi):
    # Higher is sharper; ~60–80 is a reasonable gate for 200x200ish faces
    return cv2.Laplacian(gray_roi, cv2.CV_64F).var()

def normalize(v, eps=1e-9):
    n = np.linalg.norm(v) + eps
    return v / n

def open_camera_like_capture_faces(width, height, fps, retries=3, delay=1.5):
    """
    Open the camera using the exact pipeline you confirmed works:
      libcamerasrc ! video/x-raw,format=RGB,width=...,height=...,framerate=.../1 ! videoconvert ! appsink
    Returns an opened cv2.VideoCapture or None.
    """
    pipeline = (
        "libcamerasrc ! "
        f"video/x-raw,format=RGB,width={width},height={height},framerate={fps}/1 ! "
        "videoconvert ! appsink"
    )
    cap = None
    for i in range(retries):
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if cap.isOpened():
            print("[CAM] Opened via GStreamer (RGB → videoconvert → appsink)")
            return cap
        print(f"[CAM] Open failed (attempt {i+1}/{retries}), retrying in {delay}s...")
        try:
            cap.release()
        except:
            pass
        time.sleep(delay)
    return None

def main():
    ap = argparse.ArgumentParser("Register student with SFace embeddings (no retrain)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--id", required=True, help="Student ID (primary key)")
    ap.add_argument("--class", dest="sclass", default="")
    ap.add_argument("--roll", default="")
    ap.add_argument("--count", type=int, default=20, help="Target frames to keep (10–30)")
    ap.add_argument("--show", type=int, default=1, help="Show preview window (0/1)")
    args = ap.parse_args()

    name  = args.name.strip()
    sid   = args.id.strip()
    sclass= args.sclass.strip()
    sroll = args.roll.strip()
    target= max(8, min(60, args.count))

    # Sanity: models exist
    if not (os.path.isfile(YUNET_PATH) and os.path.isfile(SFACE_PATH)):
        raise SystemExit("Missing models in ./models (yunet.onnx & sface.onnx). Download them first.")

    # DB (best-effort)
    conn = None
    try:
        conn = DB_CONNECT(**DB_CFG)
        try: conn.autocommit = True
        except: pass
        ensure_students_table(conn)
        upsert_student(conn, sid, name, sclass, sroll)
        print(f"[DB] Upserted student: {name} ({sid})")
    except Exception as e:
        print("[DB] Warning:", e)

    # Detector & recognizer (OpenCV Zoo)
    # YuNet needs input size matching the current frame size; we call setInputSize each loop
    detector = cv2.FaceDetectorYN_create(YUNET_PATH, "", (W, H), 0.6, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF_create(SFACE_PATH, "")

    # ---- Camera (same as your camera_check / capture_faces) ----
    cap = open_camera_like_capture_faces(W, H, FPS, retries=3, delay=1.5)
    if cap is None or not cap.isOpened():
        raise SystemExit("Camera not available using the verified pipeline. "
                         "Ensure no other app is using the camera, and `libcamera-hello` works.")

    if args.show:
        cv2.namedWindow("Register", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Register", W, H)

    # Audit folder (optional): save 2 aligned example crops
    folder_name = f"{name.replace(' ','_')}_{sid}"
    audit_dir = os.path.join(DATASET_DIR, folder_name)
    os.makedirs(audit_dir, exist_ok=True)

    kept, embeddings = 0, []
    saved_audits = 0

    print(f"Capturing ~{target} quality face samples for {name} ({sid}). Press 'q' to stop.")

    while kept < target:
        ok, frame_rgb = cap.read()
        if not ok:
            time.sleep(0.01); continue

        # Make it behave EXACTLY like your capture_faces: incoming frame is RGB
        # Convert to BGR before feeding YuNet/SFace (they expect BGR color order)
        frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        if MIRROR:
            frame = cv2.flip(frame, 1)

        # Detect faces (largest one)
        detector.setInputSize((frame.shape[1], frame.shape[0]))
        det = detector.detect(frame)
        faces = det[1] if det is not None else None
        if faces is None or len(faces) == 0:
            if args.show:
                cv2.imshow("Register", frame)
                if (cv2.waitKey(1) & 0xFF) == ord('q'): break
            continue

        # pick largest face
        faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
        f = faces[0]
        x, y, w, h = map(int, f[:4])
        x, y = max(0, x), max(0, y)
        x2, y2 = min(frame.shape[1], x+w), min(frame.shape[0], y+h)
        roi = frame[y:y2, x:x2]

        if roi.size == 0:
            continue

        # quality gates (brightness + sharpness)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(np.mean(gray))
        if not (40.0 < mean_brightness < 220.0):
            # too dark or bright; skip
            pass
        if sharpness_score(gray) < 60.0:
            # blurry; skip
            pass

        # Align + embed
        aligned = recognizer.alignCrop(frame, f)    # returns a cropped aligned face (BGR)
        feat = recognizer.feature(aligned)          # 128-D (or 512-D) embedding vector
        embeddings.append(normalize(feat))
        kept += 1

        # Save 2 audit crops so you can visually verify later
        if saved_audits < 2:
            audit_path = os.path.join(audit_dir, f"{folder_name}_{saved_audits:02d}.jpg")
            cv2.imwrite(audit_path, aligned)
            saved_audits += 1

        # HUD
        if args.show:
            cv2.rectangle(frame, (x,y), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, f"Kept {kept}/{target}", (10,25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            cv2.imshow("Register", frame)
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                break

    cap.release()
    if args.show:
        cv2.destroyAllWindows()

    if kept > 0:
        emb = np.vstack(embeddings)  # [N, D]
        out_path = os.path.join(EMB_DIR, f"{sid}.npy")
        np.save(out_path, emb)
        print(f"✅ Saved {emb.shape[0]} embeddings → {out_path}")
    else:
        print("No embeddings captured; nothing saved.")

    try:
        if conn: conn.close()
    except: pass

if __name__ == "__main__":
    main()
