import cv2
import numpy as np
import time
import requests

# ── 설정값 ──────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.5
DEBOUNCE_SECONDS = 3
SERVER_URL = "http://서버주소:8000/hardware/camera-status"
HW_KEY = "VIUM-HW-SECRET-KEY"
CHARGER_ID = "CHG-2024-0042"

ROI_X1, ROI_Y1 = 80, 60
ROI_X2, ROI_Y2 = 240, 180
# ────────────────────────────────────────────────

print("RC카 모델 로딩 중...")
net = cv2.dnn.readNetFromONNX('yolo11n.onnx')
print("모델 로딩 완료!")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

if not cap.isOpened():
    print("웹캠 연결 실패!")
    exit()

print("RC카 감지 시작! (Ctrl+C로 종료)")

vehicle_present = False
empty_start_time = None
last_sent_state = None
frame_count = 0

def send_signal(detected):
    global last_sent_state
    if last_sent_state == detected:
        return
    try:
        payload = {
            "charger_id": CHARGER_ID,
            "vehicle_detected": detected,
            "hw_key": HW_KEY
        }
        requests.post(SERVER_URL, json=payload, timeout=3)
        last_sent_state = detected
        print(f"서버 전송: vehicle_detected={detected}")
    except Exception as e:
        print(f"서버 전송 실패 (서버 미연결)")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    if frame_count % 5 == 0:
        roi = frame[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
        blob = cv2.dnn.blobFromImage(
            roi, 1/255.0, (320, 320),
            swapRB=True, crop=False
        )
        net.setInput(blob)
        outputs = net.forward()
        outputs = outputs[0].T
        car_detected = False

        for row in outputs:
            confidence = row[4]
            if confidence > CONFIDENCE_THRESHOLD:
                car_detected = True
                print(f"RC카 감지! (신뢰도: {confidence:.2f})")
                break

        if car_detected:
            vehicle_present = True
            empty_start_time = None
            send_signal(True)
        else:
            if empty_start_time is None:
                empty_start_time = time.time()

            elapsed = time.time() - empty_start_time
            remaining = max(0, DEBOUNCE_SECONDS - elapsed)

            if elapsed >= DEBOUNCE_SECONDS:
                if vehicle_present:
                    print("출차 확정!")
                    vehicle_present = False
                    send_signal(False)
                else:
                    print("주차 구역 비어있음")
            else:
                print(f"확인 중... {remaining:.1f}초")

    if vehicle_present:
        print("차량 있음")
    else:
        print("주차 구역 비어있음")

    time.sleep(0.1)

cap.release()
