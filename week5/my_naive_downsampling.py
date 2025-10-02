import cv2
import numpy as np

def my_naive_downsampling(old_img, ratio_y, ratio_x):
    # old_img의 height와 width
    h_old, w_old = old_img.shape

    # new_img의 height와 width
    h_new = h_old // ratio_y
    w_new = w_old // ratio_x

    # 빈 new_img 선언
    new_img = np.zeros((h_new, w_new), dtype=np.uint8)

    # new_img 픽셀 값 채워넣기
    for row in range(h_new):
        for col in range(w_new):
            new_img[row][col] = old_img[row * ratio_y][col * ratio_x]

    # new_img = old_img[::ratio_y, ::ratio_x] # 실습, 과제는 이거 말고 위의 방법으로 하자

    return new_img

def main():
    # OpenCV를 이용하여 Lena.png를 grayscale로 불러오기
    old_img = cv2.imread("./Lena.png", cv2.IMREAD_GRAYSCALE)

    # my_naive_downsampling 함수를 이용하여 old_img를 downsampling
    # ratio_y가 3이면 3으로 나눈다 이런 뜻임 (정수)
    new_img = my_naive_downsampling(old_img, 2, 2)

    # OpenCV를 이용하여 new_img 저장
    cv2.imwrite('Lena_naive_downsampling.png', new_img)

    return

if __name__ == '__main__':
    main()