import cv2
import os
import numpy as np
import pickle
import time
import tkinter as tk
from tkinter import messagebox

# Constants
DATASET_DIR = "dataset"
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
MODEL_PATH = "trainer.yml"
LABELS_PATH = "labels.pickle"

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Ensure dataset directory exists
os.makedirs(DATASET_DIR, exist_ok=True)

def show_present_popup(name_roll):
    root = tk.Tk()
    root.withdraw()
    messagebox.showinfo("Attendance", f"{name_roll} is present")
    root.destroy()

def capture_faces():
    name = input("Enter your name: ").strip()
    roll = input("Enter your roll number: ").strip()

    if not name or not roll:
        print("Name and Roll Number cannot be empty.")
        return

    label = f"{name}_{roll}"
    person_dir = os.path.join(DATASET_DIR, label)
    os.makedirs(person_dir, exist_ok=True)

    cap = cv2.VideoCapture(0)
    count = 0
    max_images = 250
    start_time = time.time()
    print("[INFO] Capturing 50 face images in 10 seconds. Look at the camera...")

    while count < max_images:
        ret, frame = cap.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = gray[y:y + h, x:x + w]
            face = cv2.resize(face, (200, 200))
            img_path = os.path.join(person_dir, f"{count+1}.jpg")
            cv2.imwrite(img_path, face)
            count += 1

            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame, f"Capturing {count}/{max_images}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            break  # Only save one face per frame

        cv2.imshow('Capturing Faces', frame)

        # Stop after 10 seconds
        if time.time() - start_time > 50 :
            break

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Saved {count} face images to {person_dir}")

def train_model():
    print("[INFO] Training model...")
    faces = []
    labels = []
    label_ids = {}
    current_id = 0

    for root, dirs, files in os.walk(DATASET_DIR):
        for file in files:
            if file.endswith("jpg") or file.endswith("png"):
                path = os.path.join(root, file)
                label = os.path.basename(root)

                if label not in label_ids: 
                    label_ids[label] = current_id
                    current_id += 1

                id_ = label_ids[label]
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                img = cv2.resize(img, (200, 200))
                faces.append(img)
                labels.append(id_)

    if not faces:
        print("[ERROR] No face data found. Please capture faces first.")
        return

    recognizer.train(faces, np.array(labels))
    recognizer.save(MODEL_PATH)

    with open(LABELS_PATH, 'wb') as f:
        pickle.dump(label_ids, f)

    print("[INFO] Model trained and saved successfully.")

def recognize_faces():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(LABELS_PATH):
        print("[ERROR] Model not trained yet. Please train first.")
        return

    recognizer.read(MODEL_PATH)
    with open(LABELS_PATH, 'rb') as f:
        label_ids = pickle.load(f)
        id_labels = {v: k for k, v in label_ids.items()}

    cap = cv2.VideoCapture(0)
    popup_shown_ids = set()
    face_timers = {}

    print("[INFO] Recognizing faces. Keep your face steady for 5 seconds...")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        current_time = time.time()

        ids_in_frame = []

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y + h, x:x + w]
            roi_gray = cv2.resize(roi_gray, (200, 200))

            id_, conf = recognizer.predict(roi_gray)

            if conf < 60:
                label = id_labels.get(id_, "Unknown")
                name_roll = label.replace("_", " ")
                label_text = f"{name_roll}"
                ids_in_frame.append(id_)

                if id_ not in face_timers:
                    face_timers[id_] = current_time
                else:
                    if (current_time - face_timers[id_]) >= 5 and id_ not in popup_shown_ids:
                        show_present_popup(name_roll)
                        popup_shown_ids.add(id_)
            else:
                label_text = "Unknown"

            # Draw rectangle and label
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, label_text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Reset timers for IDs not in frame
        for tracked_id in list(face_timers.keys()):
            if tracked_id not in ids_in_frame:
                del face_timers[tracked_id]

        cv2.imshow("Recognizing Faces", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def main():
    while True:
        print("\n--- Face Recognition Attendance System ---")
        print("1. Save face (capture face)")
        print("2. Train model")
        print("3. Recognize face")
        print("4. Exit")

        choice = input("Enter your choice: ").strip()

        if choice == '1':
            capture_faces()
        elif choice == '2':
            train_model()
        elif choice == '3':
            recognize_faces()
        elif choice == '4':
            print("Exiting program.")
            break
        else:
            print("Invalid choice. Try again.")

if __name__ == "__main__":
    main()
