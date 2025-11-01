# capture_quick_cli_sface.py
import os, time, argparse
import cv2
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

W = int(os.getenv("WIDTH", "640"))
H = int(os.getenv("HEIGHT", "480"))
FPS = int(os.getenv("FRAMERATE", "30"))
MIRROR = int(os.getenv("MIRROR", "0")) == 1

MODELS_DIR = os.path.join(BASE_DIR, "models")
DATASET_DIR= os.path.join(BASE_DIR, "dataset")
os.makedirs(DATASET_DIR, exist_ok=True)

YUNET_PATH = os.path.join(MODELS_DIR, "yunet.onnx")
SFACE_PATH = os.path.join(MODELS_DIR, "sface.onnx")

def main():
    ap = argparse.ArgumentParser("Quick aligned face capture (no DB)")
    ap.add_argument("--label", required=True, help="folder label (e.g., Name_12345)")
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--show", type=int, default=1)
    args = ap.parse_args()

    assert os.path.isfile(YUNET_PATH) and os.path.isfile(SFACE_PATH), "Missing models in ./models"

    out_dir = os.path.join(DATASET_DIR, args.label)
    os.makedirs(out_dir, exist_ok=True)

    detector = cv2.FaceDetectorYN_create(YUNET_PATH, "", (W, H), 0.6, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF_create(SFACE_PATH, "")

    PIPELINE = (
        f"libcamerasrc ! video/x-raw,width={W},height={H},framerate={FPS}/1,format=RGB ! "
        "videoconvert ! video/x-raw,format=BGR ! "
        "appsink drop=true sync=false max-buffers=1"
    )
    cap = cv2.VideoCapture(PIPELINE, cv2.CAP_GSTREAMER)
    assert cap.isOpened(), "Camera not available"

    if args.show:
        cv2.namedWindow("QuickCapture", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("QuickCapture", W, H)

    saved = 0
    while saved < args.count:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.01); continue
        if MIRROR:
            frame = cv2.flip(frame, 1)

        detector.setInputSize((frame.shape[1], frame.shape[0]))
        faces = detector.detect(frame)[1]
        if faces is None or len(faces) == 0:
            if args.show:
                cv2.imshow("QuickCapture", frame)
                if (cv2.waitKey(1) & 0xFF) == ord('q'):
                    break
            continue

        # largest face
        faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
        f = faces[0]
        aligned = recognizer.alignCrop(frame, f)
        path = os.path.join(out_dir, f"{args.label}_{saved:03d}.jpg")
        cv2.imwrite(path, aligned)
        saved += 1

        if args.show:
            x,y,w,h = map(int, f[:4])
            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
            cv2.putText(frame, f"Saved {saved}/{args.count}", (10,25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            cv2.imshow("QuickCapture", frame)
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                break

    cap.release()
    if args.show:
        cv2.destroyAllWindows()
    print(f"Saved {saved} crops → {out_dir}")

if __name__ == "__main__":
    main()
