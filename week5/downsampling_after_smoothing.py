import math
import time

import cv2
import numpy as np

def my_padding(src, pad_size, pad_type='zeros'):
    (h, w) = src.shape
    p_h, p_w = pad_size
    pad_img = np.zeros((h + p_h * 2, w + p_w * 2), dtype=np.uint8)
    pad_img[p_h:h + p_h, p_w:w + p_w] = src

    if pad_type == 'repetition':
        print('repetition padding')
        #up
        pad_img[:p_h, p_w:p_w + w] = src[0, :]
        #down
        pad_img[p_h + h:, p_w:p_w + w] = src[h-1, :]
        #left
        pad_img[:, :p_w] = pad_img[:, p_w:p_w + 1]
        #right
        pad_img[:, p_w + w:] = pad_img[:, p_w + w - 1:p_w + w]

    else:
        # else is zero padding
        print('zero padding')

    return pad_img

def my_filtering(src, kernel, pad_type='zeros'):
    (h, w) = src.shape
    (k_h, k_w) = kernel.shape

    # 직접 구현한 my_padding 함수를 이용
    img_pad = my_padding(src, ((k_h - 1) // 2, (k_w - 1) // 2), pad_type)
    print(f'<img_pad.shape>: {img_pad.shape}')

    dst = np.zeros((h, w), dtype=np.float32)
    time_start = time.time()

    # filtering 진행하는 반복문 구현
    for row in range(h):
        for col in range(w):
            new_value = 0
            for row_kernel in range(k_h):
                for col_kernel in range(k_w):
                    new_value += img_pad[row + row_kernel][col + col_kernel] * kernel[row_kernel][col_kernel]

            new_value = round(new_value)
            dst[row][col] = new_value

    print(f'filtering time: {time.time() - time_start}')

    dst = np.clip(dst, 0, 255).astype(np.uint8)  # float -> uint8 변환

    return dst

def my_get_Gaussian2D_kernel(ksize, sigma=1.0):
    #########################################
    # ToDo
    # 2D gaussian filter 만들기
    #########################################

    #2d gaussian kernel 생성
    gaus2D = np.zeros((ksize, ksize))
    for row in range(ksize):
        y = row - (ksize - 1) / 2
        for col in range(ksize):
            x = col - (ksize - 1) / 2
            gaus2D[row][col] = math.exp(-1*((x**2 + y**2)/2*(sigma**2)))

    gaus2D /= 2*math.pi*(sigma**2)
    gaus2D /= np.sum(gaus2D)

    return gaus2D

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

    # average 혹은 gaussian filter 만들기
    # 저번주차 과제 완성되었으면 가우시안 필터 쓰는걸 권장
    filter = my_get_Gaussian2D_kernel(5)

    # cv2.filter2D 함수를 통해 filtering 혹은
    # 저번주차 과제가 완성되었으면 저번주차 과제 코드로 해보기
    filtered_img = my_filtering(old_img, filter)

    # my_naive_downsampling 함수를 이용하여 filtered_img를 downsampling
    new_img = my_naive_downsampling(filtered_img, 2, 2)

    # OpenCV를 이용하여 new_img 저장
    cv2.imwrite('Lena_downsampling_after_smoothing.png', new_img)

    return

if __name__ == '__main__':
    main()