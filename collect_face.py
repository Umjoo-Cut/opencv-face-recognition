import cv2
import os

name = "willtek"
save_dir = f"dataset/{name}"
os.makedirs(save_dir, exist_ok=True)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("카메라 열기 실패")
    exit()

cascade_path = "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"

face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    print("얼굴 인식 XML 파일을 못 찾았습니다.")
    print("먼저 터미널에서 실행하세요:")
    print("sudo apt install opencv-data -y")
    exit()

count = 0
max_count = 100

print("카메라 연결 성공")
print("얼굴 데이터 저장 시작")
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
        count += 1

        face_img = gray[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (200, 200))

        file_path = f"{save_dir}/{count}.jpg"
        cv2.imwrite(file_path, face_img)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"Saved: {count}/{max_count}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    cv2.imshow("Collect Face Data", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    if count >= max_count:
        print("얼굴 데이터 저장 완료")
        break

cap.release()
cv2.destroyAllWindows()