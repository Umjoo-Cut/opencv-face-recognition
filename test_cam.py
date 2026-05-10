import cv2

# USB 카메라 연결
cap = cv2.VideoCapture(0)

# 카메라 연결 확인
if not cap.isOpened():
    print("카메라 열기 실패")
    exit()

print("카메라 연결 성공!")

while True:
    # 프레임 읽기
    ret, frame = cap.read()

    if not ret:
        print("프레임 읽기 실패")
        break

    # 화면 출력
    cv2.imshow("USB Camera Test", frame)

    # q 누르면 종료
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("프로그램 종료")
        break

# 자원 해제
cap.release()
cv2.destroyAllWindows()