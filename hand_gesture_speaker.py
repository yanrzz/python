import cv2
import mediapipe as mp
import pyttsx3
import time
import threading

tts_lock = threading.Lock()

# Inisialisasi MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# Inisialisasi Text-to-Speech (TTS) engine
engine = pyttsx3.init()

# Variabel untuk manajemen gestur dan waktu
last_gesture_time = 0
last_gesture = None
gesture_cooldown = 3  # Jeda 3 detik

# Variabel untuk menghitung FPS
prev_frame_time = 0

def speak(text):
    with tts_lock:
        print(f"Speaking: {text}")
        engine.say(text)
        engine.runAndWait()

# Memulai tangkapan video
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("Gagal mengakses kamera.")
        break

    image = cv2.flip(image, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    results = hands.process(image_rgb)

    def recognize_gesture(hand_landmarks):
        thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
        index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
        middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
        ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
        pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]

        if (index_tip.y < thumb_tip.y and middle_tip.y < thumb_tip.y and 
            ring_tip.y < thumb_tip.y and pinky_tip.y < thumb_tip.y):
            return "Halo"

        if (index_tip.y < hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP].y and
            middle_tip.y < hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_PIP].y and
            ring_tip.y > hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_PIP].y and
            pinky_tip.y > hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_PIP].y):
            return "Sampai Jumpa"
            
        return None

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            gesture = recognize_gesture(hand_landmarks)
            current_time = time.time()
            
            # --- PERUBAHAN UTAMA ADA DI BARIS INI ---
            if gesture and (gesture != last_gesture or (current_time - last_gesture_time > gesture_cooldown)):
                text_to_speak = ""
                if gesture == "Halo":
                    text_to_speak = "Halo, perkenalkan nama saya Yusran"
                elif gesture == "Sampai Jumpa":
                    text_to_speak = "Sampai jumpa"

                if text_to_speak:
                    threading.Thread(target=speak, args=(text_to_speak,)).start()
                    last_gesture_time = current_time
                    last_gesture = gesture # Simpan gestur terakhir

    # Menghitung dan menampilkan FPS
    new_frame_time = time.time()
    if (new_frame_time - prev_frame_time) > 0:
        fps = 1 / (new_frame_time - prev_frame_time)
        prev_frame_time = new_frame_time
        cv2.putText(image, f'FPS: {int(fps)}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Hand Gesture Recognition (Responsive)', image)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()