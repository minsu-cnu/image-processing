import cv2
import numpy as np
import time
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
    
    print(f'filtering time: {time.time()-time_start}')

    dst = np.clip(dst, 0, 255).astype(np.uint8) # float -> uint8 변환

    return dst

if __name__ == '__main__':
    src = cv2.imread('Lena.png', cv2.IMREAD_GRAYSCALE)
    
    # average filter 생성
    kernel = np.ones((5, 5))
    kernel /= np.sum(kernel)
    print('<kernel>')
    print(kernel)

    dst = my_filtering(src, kernel)

    print(f'src.shape: {src.shape}')
    print(f'dst.shape: {dst.shape}')

    cv2.imshow('original', src)
    cv2.imshow('dst', dst)

    cv2.imwrite('my_filtering_result.png', dst)

    cv2.waitKey()
    cv2.destroyAllWindows()