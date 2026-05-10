import cv2

# 등록자 이름
label_map = {0: "mingyu"}

# 학습 모델 불러오기
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("face_model.yml")

# 얼굴 검출기
cascade_path = "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

# USB 카메라 연결
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("카메라 열기 실패")
    exit()

print("얼굴 인식 시작")
print("q 누르면 종료")

while True:
    ret, frame = cap.read()

    if not ret:
        print("프레임 읽기 실패")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(80, 80)
    )

    for (x, y, w, h) in faces:

        # 얼굴 ROI
        face_img = gray[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (200, 200))

        # 얼굴 예측
        label, confidence = recognizer.predict(face_img)

        # confidence 낮을수록 정확
        if confidence < 65:
            name = label_map.get(label, "mingyu")
            text = f"{name}"
            color = (0, 255, 0)  # 초록
        else:
            text = "Unknown"
            color = (0, 0, 255)  # 빨강

        # 얼굴 박스
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        # 이름 표시
        cv2.putText(
            frame,
            text,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    cv2.imshow("Face Recognition", frame)

    # q 종료
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()