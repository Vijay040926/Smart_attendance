# app.py

import cv2
import streamlit as st
import mediapipe as mp
import numpy as np
import pickle
import pandas as pd
from datetime import datetime
import os
from sklearn.metrics.pairwise import cosine_similarity

# --- PATHS AND CONFIGURATIONS ---
DB_PATH = 'face_db.pkl'
REPORTS_DIR = 'attendance_reports'
os.makedirs(REPORTS_DIR, exist_ok=True)  # Create reports directory if it doesn't exist

# --- MEDIAPIPE INITIALIZATION ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils
drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

# --- PERIOCULAR LANDMARK INDICES ---
# These are specific landmark indices for eyes, eyebrows, and the bridge of the nose
PERIOCULAR_LANDMARKS = [
    # Right eye
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
    # Left eye
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398,
    # Right eyebrow
    35, 124, 46, 53, 52, 65, 55, 107, 105, 63, 70, 66,
    # Left eyebrow
    265, 353, 276, 283, 282, 295, 285, 336, 334, 293, 300, 296
]


# --- HELPER FUNCTIONS ---

def load_database():
    """Loads the face database from a pickle file."""
    if os.path.exists(DB_PATH):
        with open(DB_PATH, 'rb') as f:
            return pickle.load(f)
    return {}


def save_database(db):
    """Saves the face database to a pickle file."""
    with open(DB_PATH, 'wb') as f:
        pickle.dump(db, f)


def extract_periocular_features(landmarks):
    """Extracts and normalizes features from periocular landmarks."""
    if not landmarks:
        return None

    # Extract coordinates of periocular landmarks
    coords = np.array([[landmarks[i].x, landmarks[i].y, landmarks[i].z] for i in PERIOCULAR_LANDMARKS])

    # Normalize features: Center the coordinates around the mean (centroid)
    centroid = np.mean(coords, axis=0)
    normalized_coords = coords - centroid

    # Flatten the array to create a 1D feature vector
    return normalized_coords.flatten()


def find_identity(features, db, threshold=0.9):
    """Finds the best match for the given features in the database."""
    if not db:
        return "Unknown", 0.0

    max_similarity = -1.0
    identity = "Unknown"

    # Reshape input features to be a 2D array for cosine_similarity
    features_2d = features.reshape(1, -1)

    for name, stored_features in db.items():
        # Reshape stored features
        stored_features_2d = stored_features.reshape(1, -1)

        # Calculate cosine similarity
        similarity = cosine_similarity(features_2d, stored_features_2d)[0][0]

        if similarity > max_similarity:
            max_similarity = similarity
            if similarity >= threshold:
                identity = name

    return identity, max_similarity


def mark_attendance(name):
    """Marks attendance for a recognized person in a CSV file."""
    today_str = datetime.now().strftime('%Y-%m-%d')
    report_path = os.path.join(REPORTS_DIR, f'attendance_{today_str}.csv')

    # Read existing report or create a new one
    if os.path.exists(report_path):
        df = pd.read_csv(report_path)
    else:
        df = pd.DataFrame(columns=['Name', 'Timestamp', 'Status'])

    # Check if the person has already been marked present today
    if name not in df['Name'].values:
        new_entry = pd.DataFrame({
            'Name': [name],
            'Timestamp': [datetime.now().strftime('%H:%M:%S')],
            'Status': ['Present']
        })
        df = pd.concat([df, new_entry], ignore_index=True)
        df.to_csv(report_path, index=False)
        st.toast(f"Attendance marked for {name}!", icon="✅")


# --- STREAMLIT UI ---

st.set_page_config(page_title="Periocular Attendance System", layout="wide")
st.title("👁️ Smart Attendance System using Periocular Recognition")
st.write(
    "This system uses the eye region for face recognition, making it effective even when a person is wearing a mask.")

# Load database
face_db = load_database()

# Sidebar for mode selection
st.sidebar.header("Controls")
mode = st.sidebar.radio("Select Mode", ("Attendance", "Registration", "View Registered Users"))
confidence_threshold = st.sidebar.slider("Matching Threshold", 0.80, 1.00, 0.90, 0.01)

if mode == "Registration":
    st.header("Registration Mode")

    col1, col2 = st.columns([1, 1])

    with col1:
        name = st.text_input("Enter Name/ID:", key="reg_name").strip()
        start_registration = st.button("Start Registration", key="start_reg")

    with col2:
        st.info(
            "Instructions:\n1. Enter the name/ID.\n2. Click 'Start Registration'.\n3. Look directly at the camera.\n4. The system will automatically capture your face features.")

    FRAME_WINDOW = st.image([])
    cap = cv2.VideoCapture(0)

    if start_registration and name:
        if name in face_db:
            st.error("This name already exists in the database. Please use a different name.")
        else:
            st.warning("Please look at the camera. Capturing features...")
            features_list = []

            # Capture 20 frames for a robust average feature vector
            for i in range(20):
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to grab frame from camera.")
                    break

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(frame_rgb)

                if results.multi_face_landmarks:
                    for face_landmarks in results.multi_face_landmarks:
                        # Draw landmarks on the frame to give feedback
                        mp_drawing.draw_landmarks(
                            image=frame,
                            landmark_list=face_landmarks,
                            connections=mp_face_mesh.FACEMESH_TESSELATION,
                            landmark_drawing_spec=drawing_spec,
                            connection_drawing_spec=drawing_spec
                        )
                        features = extract_periocular_features(face_landmarks.landmark)
                        if features is not None:
                            features_list.append(features)

                FRAME_WINDOW.image(frame, channels='BGR')

            if features_list:
                # Calculate the average feature vector
                avg_features = np.mean(features_list, axis=0)
                face_db[name] = avg_features
                save_database(face_db)
                st.success(f"Successfully registered '{name}'!")
            else:
                st.error("Could not detect a face. Please try again.")

    cap.release()

elif mode == "Attendance":
    st.header("Attendance Mode")

    col1, col2 = st.columns([2, 1])

    with col1:
        FRAME_WINDOW = st.image([])
    with col2:
        st.info("The system is now scanning for registered users. Attendance will be marked automatically.")
        # Placeholder for attendance log
        log_placeholder = st.empty()

    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.error("Camera feed lost.")
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                features = extract_periocular_features(face_landmarks.landmark)
                if features is not None:
                    identity, similarity = find_identity(features, face_db, threshold=confidence_threshold)

                    # Get bounding box for text
                    h, w, _ = frame.shape
                    x_min = w
                    y_min = h
                    x_max = y_max = 0
                    for lm in face_landmarks.landmark:
                        x, y = int(lm.x * w), int(lm.y * h)
                        if x < x_min: x_min = x
                        if y < y_min: y_min = y
                        if x > x_max: x_max = x
                        if y > y_max: y_max = y

                    text = f"{identity} ({similarity:.2f})"
                    if identity != "Unknown":
                        color = (0, 255, 0)  # Green for known
                        mark_attendance(identity)
                    else:
                        color = (0, 0, 255)  # Red for unknown

                    cv2.putText(frame, text, (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)

        FRAME_WINDOW.image(frame, channels='BGR')

        # Display today's attendance report
        today_str = datetime.now().strftime('%Y-%m-%d')
        report_path = os.path.join(REPORTS_DIR, f'attendance_{today_str}.csv')
        if os.path.exists(report_path):
            df_report = pd.read_csv(report_path)
            log_placeholder.dataframe(df_report)
        else:
            log_placeholder.write("No attendance marked yet for today.")

    cap.release()

elif mode == "View Registered Users":
    st.header("Registered Users")
    if not face_db:
        st.warning("No users have been registered yet.")
    else:
        users = list(face_db.keys())
        st.write(f"Total Registered Users: **{len(users)}**")

        # Display users in a formatted way
        for user in users:
            st.markdown(f"- **{user}**")

        if st.button("Clear All Registered Users"):
            # A confirmation step to prevent accidental deletion
            if st.checkbox("I am sure I want to delete all data."):
                os.remove(DB_PATH)
                st.success("All registered users have been deleted.")
                st.experimental_rerun()