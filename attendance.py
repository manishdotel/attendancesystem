
import cv2
import os
import numpy as np
import pandas as pd
from datetime import datetime
import re

# === CONFIGURATION ===
DATASET_DIR = "dataset"
TRAINER_FILE = "trainer.yml"
NAME_MAP_FILE = "name_map.txt"
ATTENDANCE_FILE = "attendance.csv"

# === Helper: extract name and optional date from filename ===
# Expected filename format examples:
#   name_20230701_1.jpg  -> name = "name", image_date = "2023-07-01"
#   name_1.jpg            -> name = "name", image_date = "Unknown"
def parse_filename(filename):
    # Remove extension
    base = os.path.splitext(filename)[0]

    # Split by underscore
    parts = base.split('_')

    name = parts[0].lower() if len(parts) > 0 else "unknown"

    # Try find a date pattern YYYYMMDD in filename parts
    image_date = "Unknown"
    date_pattern = re.compile(r'(\d{4})(\d{2})(\d{2})')

    for part in parts[1:]:
        m = date_pattern.match(part)
        if m:
            image_date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
            break

    return name, image_date

# === STEP 1: TRAIN MODEL ===
def train_model():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".gif")
    image_paths = [os.path.join(DATASET_DIR, f) for f in os.listdir(DATASET_DIR) if f.lower().endswith(valid_extensions)]

    if not image_paths:
        print(f"No images found in dataset folder '{DATASET_DIR}'. Please add images and retry.")
        return

    face_samples = []
    ids = []
    name_map = {}
    image_dates = {}
    current_id = 0

    print(f"Found {len(image_paths)} images in dataset folder.")

    for image_path in image_paths:
        filename = os.path.basename(image_path)
        name, img_date = parse_filename(filename)

        gray_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if gray_img is None:
            print(f"Failed to read {filename}. Skipping.")
            continue

        faces = detector.detectMultiScale(gray_img)

        print(f"Processing {filename}: Detected name = '{name}', Image Date = {img_date}, Faces found = {len(faces)}")

        if len(faces) == 0:
            print(f"No faces detected in {filename}. Skipping this image.")
            continue

        if name not in name_map:
            name_map[name] = current_id
            image_dates[name] = img_date
            current_id += 1

        id = name_map[name]

        for (x, y, w, h) in faces:
            face_samples.append(gray_img[y:y + h, x:x + w])
            ids.append(id)

    if not face_samples:
        print("No face samples found. Training aborted.")
        return

    print(f"Training on {len(face_samples)} face samples from {len(name_map)} unique people.")
    recognizer.train(face_samples, np.array(ids))
    recognizer.save(TRAINER_FILE)

    # Save name map and image dates
    with open(NAME_MAP_FILE, "w") as f:
        for name, id in name_map.items():
            f.write(f"{id}:{name}:{image_dates[name]}\n")

    print("Model trained successfully.")
    print("Name mapping and image dates saved.")

# === STEP 2: MARK ATTENDANCE ===
def mark_attendance(name, image_date):
    try:
        df = pd.read_csv(ATTENDANCE_FILE)
    except FileNotFoundError:
        df = pd.DataFrame(columns=["Name", "Date", "Time", "ImageDate"])

    # Mark attendance only once per session per name
    if name not in df['Name'].values:
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")

        new_row = pd.DataFrame({
            "Name": [name],
            "Date": [date_str],
            "Time": [time_str],
            "ImageDate": [image_date]
        })
        df = pd.concat([df, new_row], ignore_index=True)
        df.to_csv(ATTENDANCE_FILE, index=False)
        print(f"Attendance marked: {name} at {date_str} {time_str}, Image Date: {image_date}")

# === STEP 3: RECOGNIZE FACES ===
def recognize_faces():
    if not os.path.exists(TRAINER_FILE):
        print("Trainer file not found. Please train the model first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(TRAINER_FILE)

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    # Load name map and image dates from file
    name_map = {}
    image_dates = {}
    with open(NAME_MAP_FILE, "r") as f:
        for line in f:
            parts = line.strip().split(':')
            if len(parts) == 3:
                id, name, img_date = parts
                name_map[int(id)] = name
                image_dates[name] = img_date

    cap = cv2.VideoCapture(0)
    print("Press 'q' to quit webcam.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from camera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        for (x, y, w, h) in faces:
            id, confidence = recognizer.predict(gray[y:y + h, x:x + w])

            if confidence < 60:
                name = name_map.get(id, "Unknown")
                img_date = image_dates.get(name, "Unknown")
                mark_attendance(name, img_date)
            else:
                name = "Unknown"
                img_date = "Unknown"

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{name}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        cv2.imshow("Face Attendance System", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# === STEP 4: MAIN MENU ===
def main():
    if not os.path.exists(DATASET_DIR):
        os.makedirs(DATASET_DIR)
        print(f"Created dataset folder: {DATASET_DIR}")

    while True:
        print("\n=== FACE ATTENDANCE SYSTEM ===")
        print("1. Train Model")
        print("2. Start Attendance")
        print("3. Exit")

        choice = input("Select an option (1/2/3): ")
        if choice == '1':
            train_model()
        elif choice == '2':
            recognize_faces()
        elif choice == '3':
            print("Exiting...")
            break
        else:
            print("Invalid choice. Try again.")

if __name__ == "__main__":
    main()