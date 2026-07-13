import time
import csv
import cv2
import threading
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode

# Explicitly define the connections between the 21 nodes (Hand Skeleton Map)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),           # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),           # Index Finger
    (5, 9), (9, 10), (10, 11), (11, 12),      # Middle Finger
    (9, 13), (13, 14), (14, 15), (15, 16),    # Ring Finger
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20) # Pinky & Palm base
]

# Cache interface
class HandDataCache:
    def __init__(self):
        self.latest_result = None
        self.lock = threading.Lock()

    def update(self, result: HandLandmarkerResult):
        """Stores the absolute newest frame data from the AI."""
        with self.lock:
            self.latest_result = result

    def get_current_data(self):
        """Retrieves the snapshot currently sitting in the cache."""
        with self.lock:
            return self.latest_result

# Initialize cache interface
hand_cache = HandDataCache()

# Dumps live data straight into the cache
def print_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    hand_cache.update(result)

# CSV Setup
csv_file = open('cached_hand_snapshots.csv', mode='w', newline='')
csv_writer = csv.writer(csv_file)
csv_writer.writerow(['Timestamp_MS', 'Hand_Label', 'Landmark_ID', 'X', 'Y', 'Z'])

# Configure Landmarker
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=print_result
)

# Webcam loop
cap = cv2.VideoCapture(0)

with HandLandmarker.create_from_options(options) as landmarker:
    print("System active. Press 'c' to extract from cache to CSV. Press 'q' to quit.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        h, w, _ = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        frame_timestamp_ms = int(time.time() * 1000)

        # Feed frame to update cache asynchronously
        landmarker.detect_async(mp_image, frame_timestamp_ms)

        # --- VISUAL HUD & MANUAL NODE DRAWING COMPONENT ---
        snapshot = hand_cache.get_current_data()

        # Draw Cache UI Box Background (Top-Left)
        cv2.rectangle(frame, (10, 10), (320, 130), (40, 40, 40), -1)
        cv2.rectangle(frame, (10, 10), (320, 130), (0, 255, 0), 2)
        cv2.putText(frame, "LIVE CACHE STATUS", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if snapshot and snapshot.hand_landmarks:
            for hand_index, landmarks in enumerate(snapshot.hand_landmarks):
                # 1. Fetch Confidence & Handedness
                handedness_info = snapshot.handedness[hand_index][0]
                hand_label = handedness_info.category_name
                confidence = handedness_info.score * 100

                # 2. Render text into HUD
                y_offset = 65 + (hand_index * 45)
                if y_offset < 130:
                    cv2.putText(frame, f"Hand: {hand_label}", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    cv2.putText(frame, f"Confidence: {confidence:.1f}%", (20, y_offset + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                # Map normalized coordinates to actual pixel locations
                pixel_points = {}
                for idx, lm in enumerate(landmarks):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    pixel_points[idx] = (cx, cy)

                # 3. Draw Connecting Lines (Bones)
                for connection in HAND_CONNECTIONS:
                    start_idx, end_idx = connection
                    if start_idx in pixel_points and end_idx in pixel_points:
                        cv2.line(frame, pixel_points[start_idx], pixel_points[end_idx], (0, 255, 0), 2)

                # 4. Draw Key Joint Points (Nodes)
                for idx, pt in pixel_points.items():
                    cv2.circle(frame, pt, 4, (0, 0, 255), -1)

                # 5. Tag Index Finger Tip explicitly for node verification
                if 8 in pixel_points:
                    cv2.putText(frame, "ID: 8", (pixel_points[8][0] + 10, pixel_points[8][1]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        else:
            cv2.putText(frame, "CACHE EMPTY (No Hand)", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # Display the video frame
        cv2.imshow('Live Tracking', frame)
        key = cv2.waitKey(1) & 0xFF

        # Extract from Cache on Command
        if key == ord('c'):
            if snapshot and snapshot.hand_landmarks:
                print(f"\n[Extraction] Pulling frame {frame_timestamp_ms}ms from cache...")

                for hand_index, hand_landmarks in enumerate(snapshot.hand_landmarks):
                    hand_label = snapshot.handedness[hand_index][0].category_name

                    for idx, landmark in enumerate(hand_landmarks):
                        csv_writer.writerow([frame_timestamp_ms, hand_label, idx, landmark.x, landmark.y, landmark.z])

                print(f"-> Successfully saved 21 coordinates for [{hand_label}] hand to CSV!")
            else:
                print("\n[Cache Empty] No hand data is currently active in the cache.")

        elif key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
csv_file.close()
print("\nCache stopped. Output written safely to file.")