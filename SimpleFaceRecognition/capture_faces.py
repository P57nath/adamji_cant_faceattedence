# capture_faces.py (fast)
import os, time, re, cv2, threading, queue
from datetime import datetime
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

# ---- GUI (Tk) with image display ----
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

cv2.setUseOptimized(True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

# ====== Config ======
DB_CFG = dict(
    host=os.getenv("DB_HOST", "localhost"),
    user=os.getenv("DB_USER", "facelogger"),
    password=os.getenv("DB_PASSWORD", "Prious1234"),
    database=os.getenv("DB_NAME", "facelog"),
)

WIDTH  = int(os.getenv("WIDTH", "640"))
HEIGHT = int(os.getenv("HEIGHT", "480"))
FPS    = int(os.getenv("FRAMERATE", "30"))

TARGET_SAMPLES = 60          # number of crops to save
SAVE_FULL_FRAME_TOO = False  # set True to also save full frames

# Save format & params (JPEG is much faster than PNG)
SAVE_FORMAT = "jpg"  # "jpg" or "png"
SAVE_PARAMS = [cv2.IMWRITE_JPEG_QUALITY, 90] if SAVE_FORMAT == "jpg" else [cv2.IMWRITE_PNG_COMPRESSION, 1]

# Detection speed tweaks
DETECT_DOWNSCALE = 0.5       # detect on half-res for big speed boost
CASCADE_SCALE    = 1.1       # haar scaleFactor
CASCADE_NEIGH    = 5         # haar minNeighbors
MIN_FACE_SIZE    = (80, 80)  # minSize at full-res equivalent

CASCADE_PATH = os.path.join(BASE_DIR, "cascades", "haarcascade_frontalface_default.xml")
DATASET_ROOT = os.path.join(BASE_DIR, "dataset")
os.makedirs(DATASET_ROOT, exist_ok=True)

# ====================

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

def safe_dirname(s):
    s = s.strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^A-Za-z0-9_\-.]", "", s)
    return s

# ---------- async saver thread ----------
class Saver(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.q = queue.Queue()
        self.running = True

    def enqueue(self, path, img):
        if self.running:
            self.q.put((path, img))

    def stop(self):
        self.running = False
        # drain
        while not self.q.empty():
            try:
                path, img = self.q.get_nowait()
                cv2.imwrite(path, img, SAVE_PARAMS)
            except Exception:
                pass

    def run(self):
        while self.running:
            try:
                path, img = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                cv2.imwrite(path, img, SAVE_PARAMS)
            except Exception:
                pass

# ----------------------------------------

class CaptureApp:
    def __init__(self, root):
        self.root = root
        root.title("Student Registration + Face Capture (fast)")

        # Left: camera preview
        self.preview = tk.Label(root, bd=2, relief="sunken")
        self.preview.grid(row=0, column=0, rowspan=8, padx=8, pady=8)

        # Right: form
        ttk.Label(root, text="Student Name").grid(row=0, column=1, sticky="w", padx=6, pady=(12,2))
        self.name_var = tk.StringVar()
        ttk.Entry(root, textvariable=self.name_var, width=28).grid(row=1, column=1, sticky="ew", padx=6)

        ttk.Label(root, text="Student ID (Primary Key)").grid(row=2, column=1, sticky="w", padx=6, pady=(12,2))
        self.id_var = tk.StringVar()
        ttk.Entry(root, textvariable=self.id_var, width=28).grid(row=3, column=1, sticky="ew", padx=6)

        ttk.Label(root, text="Class").grid(row=4, column=1, sticky="w", padx=6, pady=(12,2))
        self.class_var = tk.StringVar()
        ttk.Entry(root, textvariable=self.class_var, width=28).grid(row=5, column=1, sticky="ew", padx=6)

        ttk.Label(root, text="Roll").grid(row=6, column=1, sticky="w", padx=6, pady=(12,2))
        self.roll_var = tk.StringVar()
        ttk.Entry(root, textvariable=self.roll_var, width=28).grid(row=7, column=1, sticky="ew", padx=6)

        btns = ttk.Frame(root)
        btns.grid(row=8, column=0, columnspan=2, pady=8)
        self.start_btn = ttk.Button(btns, text="Start Capture", command=self.start_capture)
        self.start_btn.pack(side="left", padx=6)
        self.stop_btn = ttk.Button(btns, text="Stop", command=self.stop_capture, state="disabled")
        self.stop_btn.pack(side="left", padx=6)

        self.status = tk.StringVar(value="Idle.")
        ttk.Label(root, textvariable=self.status).grid(row=9, column=0, columnspan=2, sticky="w", padx=8, pady=(0,8))

        # OpenCV: cascade
        self.face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
        if self.face_cascade.empty():
            messagebox.showerror("Error", f"Cannot load Haar cascade at:\n{CASCADE_PATH}")
            root.destroy(); return

        # Camera via libcamera -> BGR with low latency
        self.PIPELINE = (
            f"libcamerasrc ! "
            f"video/x-raw,width={WIDTH},height={HEIGHT},framerate={FPS}/1,format=RGB ! "
            "videoconvert ! video/x-raw,format=BGR ! "
            "appsink drop=true sync=false max-buffers=1"
        )
        self.cap = cv2.VideoCapture(self.PIPELINE, cv2.CAP_GSTREAMER)
        if not self.cap.isOpened():
            messagebox.showerror("Camera error", "Could not open camera via libcamera pipeline.")
            root.destroy(); return

        # DB
        try:
            self.conn = DB_CONNECT(**DB_CFG)
            try: self.conn.autocommit = True
            except: pass
            ensure_students_table(self.conn)
        except Exception as e:
            self.conn = None
            messagebox.showwarning("DB warning", f"DB connection failed; continuing without DB.\n{e}")

        # runtime state
        self.running = True
        self.capturing = False
        self.saved = 0
        self.person_dir = None
        self.folder_base = None
        self.after_id = None

        # async saver
        self.saver = Saver(); self.saver.start()

        # start loop
        self.after_id = self.root.after(1, self.update_video)  # tighter loop

    def start_capture(self):
        name = self.name_var.get().strip()
        sid  = self.id_var.get().strip()
        scls = self.class_var.get().strip()
        srol = self.roll_var.get().strip()

        if not name or not sid:
            messagebox.showerror("Missing info", "Please enter both Student Name and Student ID.")
            return

        # Upsert student into DB
        if self.conn:
            try:
                upsert_student(self.conn, sid, name, scls, srol)
            except Exception as e:
                messagebox.showwarning("DB warning", f"Could not upsert student:\n{e}")

        # Dataset folder: Name_ID
        folder_name = safe_dirname(f"{name}_{sid}")
        self.person_dir = os.path.join(DATASET_ROOT, folder_name)
        os.makedirs(self.person_dir, exist_ok=True)
        self.folder_base = folder_name

        # reset counters
        self.saved = 0
        self.capturing = True
        self.status.set(f"Capturing for {name} ({sid}) → {self.person_dir}")
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")

    def stop_capture(self):
        self.capturing = False
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status.set("Stopped. You can edit info and start again.")

    def update_video(self):
        if not self.running or not self.root.winfo_exists():
            return

        ok, frame = self.cap.read()
        if ok:
            # --- fast detection path: downscale + gray + equalize ---
            if DETECT_DOWNSCALE != 1.0:
                small = cv2.resize(frame, (0,0), fx=DETECT_DOWNSCALE, fy=DETECT_DOWNSCALE)
                gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                cv2.equalizeHist(gray_small, gray_small)
                min_w = max(1, int(MIN_FACE_SIZE[0] * DETECT_DOWNSCALE))
                min_h = max(1, int(MIN_FACE_SIZE[1] * DETECT_DOWNSCALE))
                faces_small = self.face_cascade.detectMultiScale(
                    gray_small, CASCADE_SCALE, CASCADE_NEIGH, minSize=(min_w, min_h)
                )
                # map boxes back to full-res
                faces = []
                if len(faces_small) > 0:
                    sx = sy = 1.0 / DETECT_DOWNSCALE
                    for (x,y,w,h) in faces_small:
                        faces.append((int(x*sx), int(y*sy), int(w*sx), int(h*sy)))
            else:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                cv2.equalizeHist(gray, gray)
                faces = self.face_cascade.detectMultiScale(
                    gray, CASCADE_SCALE, CASCADE_NEIGH, minSize=MIN_FACE_SIZE
                )

            # draw first face + save as fast as we detect (no fixed interval)
            if self.capturing and self.person_dir and self.saved < TARGET_SAMPLES and len(faces) > 0:
                (x,y,w,h) = max(faces, key=lambda r: r[2]*r[3])  # largest face
                cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

                # Prepare crops
                face_gray  = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
                face_200   = cv2.resize(face_gray, (200,200))
                fname_base = f"{self.folder_base}_{self.saved:03d}.{SAVE_FORMAT}"
                face_path  = os.path.join(self.person_dir, fname_base)
                self.saver.enqueue(face_path, face_200)

                if SAVE_FULL_FRAME_TOO:
                    full_path = os.path.join(self.person_dir, f"{self.folder_base}_{self.saved:03d}_full.{SAVE_FORMAT}")
                    self.saver.enqueue(full_path, frame.copy())

                self.saved += 1
                self.status.set(f"Saved {self.saved}/{TARGET_SAMPLES} → {self.person_dir}")

                if self.saved >= TARGET_SAMPLES:
                    self.capturing = False
                    self.start_btn.config(state="disabled")
                    self.stop_btn.config(state="disabled")
                    self.status.set(f"Done. Saved {self.saved} images. Closing...")
                    self.root.after(400, self.on_close)
            else:
                # Draw any face just for feedback
                if len(faces) > 0:
                    (x,y,w,h) = max(faces, key=lambda r: r[2]*r[3])
                    cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

            # HUD
            cv2.putText(frame, f"{WIDTH}x{HEIGHT}@{FPS}  Capturing:{self.capturing}  Saved:{self.saved}/{TARGET_SAMPLES}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            # Convert BGR -> RGB for Tk
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            self.preview.imgtk = imgtk
            self.preview.configure(image=imgtk)

        # re-schedule ASAP (but let Tk breathe)
        self.after_id = self.root.after(1, self.update_video)

    def on_close(self):
        self.running = False
        try:
            if self.after_id is not None:
                self.root.after_cancel(self.after_id)
                self.after_id = None
        except Exception:
            pass
        try: self.cap.release()
        except: pass
        try:
            if self.conn: self.conn.close()
        except: pass
        try:
            if self.saver:
                self.saver.stop()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass

if __name__ == "__main__":
    root = tk.Tk()
    app = CaptureApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.columnconfigure(0, weight=1)
    root.columnconfigure(1, weight=0)
    root.mainloop()
