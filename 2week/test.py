import numpy as np
import cv2

# uint8_image = np.full((200, 200), 128, dtype=np.uint8)
# cv2.imwrite('gray_image_save.png', uint8_image)
#
# gray_image = np.full((200, 200), 1, dtype=np.float32)
# uint8_image = np.clip(np.round(gray_image * 128), 0, 255).astype(np.uint8)
# cv2.imwrite('gray_image_save_float.png', uint8_image)

# uint8_image_2 = np.clip(np.round(gray_image * 255), 0, 255).astype(np.uint8)
# uint8_image = cv2.cvtColor(uint8_image_2, cv2.COLOR_BGR2RGB)
# uint8_image_3 = cv2.add(uint8_image, uint8_image_2)
# cv2.imshow('gpgp', uint8_image_3)
# print(uint8_image[0:5, 0:5])
# print(uint8_image_2[0:5, 0:5])
# print(uint8_image_3[0:5, 0:5])
# print(uint8_image.shape)

# src = np.zeros((300, 300, 3), dtype=np.uint8)
# src[0:100, 0:100] = [255, 0, 255]
#
# cv2.imshow("asd", src)

# src = cv2.imread('./Lena.png')
# print(type(src))
# print(src.dtype)
# print(src.shape)
#
# cv2.imshow('Lena', src)

# src1 = np.zeros((300, 200))
# src2 = np.zeros((300, 200), dtype=np.uint8)
#
# src1[:100] = 0
# src1[100:200] = 0.5
# src1[200:] = 1
#
# src2[:100] = 0
# src2[100:200] = 127
# src2[200:] = 255
#
# cv2.imshow('src1', src1)
# cv2.imshow('src2', src2)

# src = cv2.imread("./Lena.png")
# dst1 = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
# dst2 = (src[:, :, 0] * 1/3 +
#         src[:, :, 1] * 1/3 +
#         src[:, :, 2] * 1/3)
# dst3 = (src[:, :, 0] * 0.0721 +
#         src[:, :, 1] * 0.7154 +
#         src[:, :, 2] * 0.2125)
#
# dst2 = np.round(dst2).astype(np.uint8)
# dst3 = np.round(dst3).astype(np.uint8)
#
# cv2.imshow("Original", src)
# cv2.imshow("Gray (cvtColor)", dst1)
# cv2.imshow("Gray (1/3)", dst2)
# cv2.imshow("Gray (formula)", dst3)
#
# cv2.waitKey()
# cv2.destroyAllWindows()

from tqdm import tqdm

video_file = "./jin.avi"
cap = cv2.VideoCapture(video_file)

if cap.isOpened():
    fps = 30.0
    fourcc = cv2.VideoWriter_fourcc(*'DIVX')
    h, w = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    out = cv2.VideoWriter("./record_color.avi", fourcc, fps, (w, h), isColor=True)

    for i in tqdm(range(1000000)):
        ret, frame = cap.read()
        if ret:
            cv2.namedWindow(video_file, flags=cv2.WINDOW_NORMAL)
            cv2.imshow(video_file, frame)
            out.write(frame)
            if cv2.waitKey(int(1000/fps)) != -1:
                break
        else:
            break
        print(i, end = ' ')

    out.release()

cap.release()
cv2.destroyAllWindows()