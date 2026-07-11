"""
Controls:
    q - quit
    s - save a screenshot to disk
    l - toggle landmark drawing on/off
"""
import time
import math
from collections import deque, Counter

import cv2
import mediapipe as mp
class GestureRecognizer:
    """Turns a set of 21 hand landmarks into a finger-state pattern and a
    human-readable gesture name."""

    TIP_IDS = [4, 8, 12, 16, 20]      
    PIP_IDS = [2, 6, 10, 14, 18]      

    @staticmethod
    def _dist(a, b):
        return math.hypot(a.x - b.x, a.y - b.y)

    @classmethod
    def finger_states(cls, landmarks):
        """Returns a list of 5 booleans: [thumb, index, middle, ring, pinky]
        indicating whether each finger is extended."""
        wrist = landmarks[0]
        states = []

        # Thumb: compare tip-to-pinky_mcp distance against thumb_mcp-to-pinky_mcp
        # distance. This works regardless of hand rotation or which hand it is.
        thumb_tip = landmarks[4]
        thumb_mcp = landmarks[2]
        pinky_mcp = landmarks[17]
        thumb_extended = cls._dist(thumb_tip, pinky_mcp) > cls._dist(thumb_mcp, pinky_mcp) * 1.15
        states.append(thumb_extended)

        # Other four fingers: a finger is "extended" if its tip is farther
        # from the wrist than its PIP joint is. This tolerates a tilted hand
        # much better than a plain y-coordinate check.
        for tip_id, pip_id in zip(cls.TIP_IDS[1:], cls.PIP_IDS[1:]):
            tip = landmarks[tip_id]
            pip = landmarks[pip_id]
            extended = cls._dist(tip, wrist) > cls._dist(pip, wrist) * 1.05
            states.append(extended)

        return states

    @classmethod
    def classify(cls, landmarks):
        thumb, index, middle, ring, pinky = cls.finger_states(landmarks)
        pattern = (thumb, index, middle, ring, pinky)

        # Special case: OK sign -> thumb tip and index tip close together,
        # other three fingers extended.
        thumb_tip, index_tip = landmarks[4], landmarks[8]
        if cls._dist(thumb_tip, index_tip) < 0.05 and middle and ring and pinky:
            return "OK Sign"

        if pattern == (True, True, True, True, True):
            return "Open Palm"
        if pattern == (False, False, False, False, False):
            return "Fist"
        if pattern == (False, True, False, False, False):
            return "Pointing"
        if pattern == (False, True, True, False, False):
            return "Peace / Victory"
        if pattern == (False, True, True, True, False):
            return "Three"
        if pattern == (True, True, False, False, True):
            return "Call Me"
        if pattern == (False, True, False, False, True):
            return "Rock On"
        if pattern == (True, False, False, False, False):
            # Distinguish thumbs up vs down using vertical thumb direction.
            wrist_y = landmarks[0].y
            thumb_tip_y = landmarks[4].y
            return "Thumbs Up" if thumb_tip_y < wrist_y else "Thumbs Down"

        extended_count = sum(pattern)
        if extended_count >= 4:
            return "Open Palm"
        if extended_count <= 1:
            return "Fist"
        return "Partial / Unknown"


class GestureSmoother:
    """Keeps a short rolling history per hand slot and returns the most
    common recent gesture, avoiding frame-to-frame flicker."""

    def __init__(self, history_len=7):
        self.history_len = history_len
        self.buffers = {}  # slot_index -> deque

    def update(self, slot_index, gesture):
        buf = self.buffers.setdefault(slot_index, deque(maxlen=self.history_len))
        buf.append(gesture)
        most_common, _ = Counter(buf).most_common(1)[0]
        return most_common

    def clear_unused(self, active_slots):
        for key in list(self.buffers.keys()):
            if key not in active_slots:
                del self.buffers[key]


# --------------------------------------------------------------------------- #
# Main application
# --------------------------------------------------------------------------- #

def main():
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access the webcam.")
        return

    smoother = GestureSmoother(history_len=7)
    draw_landmarks = True
    prev_time = time.time()
    screenshot_count = 0

    print("Hand Tracking Started! Press 'q' to quit, 's' to screenshot, 'l' to toggle landmarks.")

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        active_slots = set()

        if results.multi_hand_landmarks and results.multi_handedness:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                hand_label = results.multi_handedness[idx].classification[0].label
                active_slots.add(idx)

                raw_gesture = GestureRecognizer.classify(hand_landmarks.landmark)
                gesture = smoother.update(idx, raw_gesture)

                if draw_landmarks:
                    mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )

                # Highlight fingertips
                for tip_id in GestureRecognizer.TIP_IDS:
                    lm = hand_landmarks.landmark[tip_id]
                    x, y = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (x, y), 8, (255, 0, 255), cv2.FILLED)

                # Label near the wrist
                wrist = hand_landmarks.landmark[0]
                wx, wy = int(wrist.x * w), int(wrist.y * h)
                label_text = f"{hand_label}: {gesture}"
                (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (wx - 5, wy + 10), (wx + tw + 5, wy + th + 20), (0, 0, 0), cv2.FILLED)
                cv2.putText(frame, label_text, (wx, wy + th + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        smoother.clear_unused(active_slots)

        # FPS
        now = time.time()
        fps = 1.0 / (now - prev_time) if now != prev_time else 0.0
        prev_time = now
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        if not (results.multi_hand_landmarks):
            cv2.putText(frame, "No hand detected", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

        # Key legend
        legend = "q: quit | s: screenshot | l: toggle landmarks"
        cv2.putText(frame, legend, (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Hand Gesture Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            screenshot_count += 1
            filename = f"gesture_screenshot_{screenshot_count}.png"
            cv2.imwrite(filename, frame)
            print(f"Saved {filename}")
        elif key == ord('l'):
            draw_landmarks = not draw_landmarks

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()