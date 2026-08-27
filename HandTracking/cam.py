import argparse
import collections
import sys
import time

try:
    import cv2
except ImportError:
    print(
        "opencv-python belum terpasang. Jalankan: pip install opencv-python mediapipe",
        file=sys.stderr,
    )
    raise

try:
    import mediapipe as mp
except ImportError:
    print(
        "mediapipe belum terpasang. Jalankan: pip install mediapipe opencv-python",
        file=sys.stderr,
    )
    raise

# Beberapa instalasi bisa membuat mediapipe tidak memiliki `solutions`.
if not hasattr(mp, "solutions"):
    raise ImportError(
        "mediapipe terpasang tetapi tidak memiliki mp.solutions. "
        "Coba reinstall: pip install -U mediapipe"
    )


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def get_finger_states(handedness_label: str, lm) -> dict:
    """Heuristik seperti homecam.html, ditambah perbaikan thumb lebih stabil."""

    tips = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
    pips = {"index": 6, "middle": 10, "ring": 14, "pinky": 18}
    thumb_anchor = 3  # IP

    index_up = lm[tips["index"]].y < lm[pips["index"]].y
    middle_up = lm[tips["middle"]].y < lm[pips["middle"]].y
    ring_up = lm[tips["ring"]].y < lm[pips["ring"]].y
    pinky_up = lm[tips["pinky"]].y < lm[pips["pinky"]].y

    # Thumb: gabungkan vertikal + lateral (handedness-aware), agar tidak mudah flip
    # saat orientasi kamera/mirroring.
    thumb_tip = lm[tips["thumb"]]
    thumb_ip = lm[thumb_anchor]
    wrist = lm[0]

    thumb_up_by_y = (thumb_tip.y < wrist.y) and (thumb_tip.y < thumb_ip.y)

    if handedness_label == "Right":
        thumb_up_by_x = thumb_tip.x < thumb_ip.x
    else:
        thumb_up_by_x = thumb_tip.x > thumb_ip.x

    thumb_up = thumb_up_by_y or thumb_up_by_x

    return {
        "thumb": thumb_up,
        "index": index_up,
        "middle": middle_up,
        "ring": ring_up,
        "pinky": pinky_up,
    }


def classify_gesture(fingers: dict) -> dict:
    b = sum(1 for v in fingers.values() if v)

    if (
        fingers["thumb"]
        and fingers["index"]
        and fingers["middle"]
        and fingers["ring"]
        and fingers["pinky"]
    ):
        return {
            "name": "TANGAN TERBUKA",
            "score": 1.0,
            "explain": "Semua jari terdeteksi terangkat (heuristik landmark).",
        }

    if (not fingers["index"]) and (not fingers["middle"]) and (not fingers["ring"]) and (not fingers["pinky"]):
        thumb_part = 0.65 if fingers["thumb"] else 0.85
        return {
            "name": "TELAPAK / JARI TERKUNCI",
            "score": thumb_part,
            "explain": "Index–pinky terdeteksi tidak terangkat (jari terkunci/terlipat).",
        }

    if fingers["index"] and (not fingers["middle"]) and (not fingers["ring"]) and (not fingers["pinky"]):
        return {
            "name": "SIGN 1 (contoh)",
            "score": 0.9,
            "explain": "Hanya jari telunjuk terdeteksi terangkat.",
        }

    if fingers["index"] and fingers["middle"] and (not fingers["ring"]) and (not fingers["pinky"]):
        thumb_penalty = 0.05 if fingers["thumb"] else 0.0
        return {
            "name": "SIGN 2 (contoh)",
            "score": clamp01(0.92 - thumb_penalty),
            "explain": "Telunjuk & jari tengah terangkat.",
        }

    if fingers["index"] and fingers["pinky"] and (not fingers["middle"]) and (not fingers["ring"]):
        return {
            "name": "DUA JARI (V mini - contoh)",
            "score": 0.75,
            "explain": "Telunjuk & kelingking terdeteksi terangkat.",
        }

    if b >= 4:
        return {
            "name": "TANGAN TERBUKA (variasi)",
            "score": 0.55,
            "explain": "Mayoritas jari terangkat, namun ada ketidakkonsistenan deteksi.",
        }
    if b == 3:
        return {
            "name": "GESTURE KOMPONEN 3 (contoh)",
            "score": 0.45,
            "explain": "Terdeteksi 3 jari terangkat.",
        }
    if b == 2:
        return {
            "name": "GESTURE KOMPONEN 2 (contoh)",
            "score": 0.35,
            "explain": "Terdeteksi 2 jari terangkat.",
        }
    if b == 1:
        return {
            "name": "GESTURE KOMPONEN 1 (contoh)",
            "score": 0.25,
            "explain": "Terdeteksi 1 jari terangkat.",
        }

    return {
        "name": "TIDAK JELAS / ISTIRAHAT",
        "score": 0.15,
        "explain": "Tidak ada pola jari yang jelas.",
    }


def compute_consistency(history, size: int = 14) -> float:
    if not history:
        return 0.0
    counts = collections.Counter(history)
    top = max(counts.values())
    return top / float(size)


def main():
    parser = argparse.ArgumentParser(description="SmartCam Isyarat (Python + MediaPipe Hands) - MVP heuristik")
    parser.add_argument("--camera", type=int, default=0, help="Index kamera (default: 0)")
    parser.add_argument("--max-hands", type=int, default=1, help="Jumlah tangan yang dideteksi (default: 1)")
    parser.add_argument("--history", type=int, default=14, help="Ukuran history untuk konsistensi (default: 14)")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Gagal membuka kamera.", file=sys.stderr)
        sys.exit(1)

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=args.max_hands,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    history = collections.deque(maxlen=args.history)

    last_print = 0.0
    gesture_text = "—"
    gesture_explain = ""
    gesture_score_pct = 0
    consistency_pct = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        h, w = frame.shape[:2]

        hands_count = 0
        detected_hand_label = "—"
        fingers_out = None

        if results.multi_hand_landmarks:
            hands_count = len(results.multi_hand_landmarks)

            lm = results.multi_hand_landmarks[0]
            handedness_label = "Right"
            if results.multi_handedness:
                handedness_label = results.multi_handedness[0].classification[0].label
            detected_hand_label = handedness_label

            mp_drawing.draw_landmarks(
                frame,
                lm,
                mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style(),
            )

            fingers_out = get_finger_states(handedness_label, lm.landmark)
            classification = classify_gesture(fingers_out)

            history.append(classification["name"])
            gesture_text = classification["name"]
            gesture_explain = classification["explain"]
            gesture_score_pct = int(round(classification["score"] * 100))

            consistency = compute_consistency(list(history), size=args.history)
            consistency_pct = int(round(consistency * 100)) if history else 0
        else:
            history.clear()
            gesture_text = "—"
            gesture_explain = "Arahkan tangan ke kamera."
            gesture_score_pct = 0
            consistency_pct = 0

        # overlay teks
        pad = 12
        box_x, box_y = pad, pad
        box_w = int(w * 0.62)
        overlay = frame.copy()
        cv2.rectangle(overlay, (box_x, box_y), (box_x + box_w, box_y + 110), (10, 20, 40), -1)
        cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

        cv2.putText(frame, f"Gesture: {gesture_text}", (box_x + 10, box_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 235, 255), 2)
        cv2.putText(frame, f"Score: {gesture_score_pct}%", (box_x + 10, box_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 220, 255), 2)
        cv2.putText(frame, f"Konsistensi: {consistency_pct}%", (box_x + 10, box_y + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 255, 200), 2)

        cv2.putText(
            frame,
            f"Hands: {hands_count} | Tangan terdeteksi: {detected_hand_label}",
            (pad, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            2,
        )

        if fingers_out is not None:
            fine = " ".join([k[0].upper() + ("1" if v else "0") for k, v in fingers_out.items()])
        else:
            fine = ""

        cv2.putText(
            frame,
            gesture_explain[:55] + ("..." if len(gesture_explain) > 55 else ""),
            (pad, h - 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (230, 230, 230),
            2,
        )
        if fine:
            cv2.putText(frame, f"Fingers: {fine}", (pad, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 220, 255), 2)

        cv2.imshow("SmartCam Isyarat (Python MVP)", frame)

        now = time.time()
        if now - last_print > 0.8:
            last_print = now
            if gesture_text != "—":
                print(
                    f"[INFO] {gesture_text} | score={gesture_score_pct}% | konsistensi={consistency_pct}% | hands={hands_count} | label={detected_hand_label}"
                )

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

