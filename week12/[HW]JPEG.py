import numpy as np
import cv2
import pandas as pd

def Quantization_matrix(scale=1, n=8):
    if n == 8:
        quantization_matrix = np.array(
            [[16, 11, 10, 16, 24, 40, 51, 61],
             [12, 12, 14, 19, 26, 58, 60, 55],
             [14, 13, 16, 24, 40, 57, 69, 56],
             [14, 17, 22, 29, 51, 87, 80, 62],
             [18, 22, 37, 56, 68, 109, 103, 77],
             [24, 35, 55, 64, 81, 104, 113, 92],
             [49, 64, 78, 87, 103, 121, 120, 101],
             [72, 92, 95, 98, 112, 100, 103, 99]])
    return quantization_matrix * scale


def img2blocks(input_img, n=8):
    blocks = []
    input_img = input_img.astype(np.uint64)
    img_row, img_col = input_img.shape

    for block_start_row in range(0, img_row, n):
        for block_start_col in range(0, img_row, n):
            blocks.append(input_img[block_start_row:block_start_row + n, block_start_col:block_start_col + n])

    return np.array(blocks)


def blocks2img(blocks, img_shape, n=8):
    img = np.zeros(img_shape, dtype=np.uint64)
    img_row, img_col = img_shape
    block_count_row = img_row // n
    block_count_col = img_col // n

    for block_idx in range(len(blocks)):
        block = blocks[block_idx]
        img_start_row = (block_idx // block_count_row) * n
        img_start_col = (block_idx % block_count_col) * n

        img[img_start_row:img_start_row + n, img_start_col:img_start_col + n] = block

    return img


def C(w, n=8):
    result = None
    if w == 0:
        result = np.sqrt(1/n)
    else:
        result = np.sqrt(2/n)

    return result


def DCT(subtract_result, n=8):
    subtract_result = subtract_result.copy().astype(np.float64)
    DCT_result = np.zeros(subtract_result.shape, dtype=subtract_result.dtype)
    DCT_row, DCT_col = DCT_result.shape

    for v in range(DCT_row):
        for u in range(DCT_col):
            for y in range(n):
                for x in range(n):
                    DCT_result[v][u] += subtract_result[y][x] * np.cos(((2*y + 1) * v * np.pi) / (2 * n)) * np.cos(((2*x + 1) * u * np.pi) / (2 * n))

            DCT_result[v][u] *= C(v, n) * C(u, n)

    return DCT_result


def IDCT(inverse_quantization_result, n=8):
    inverse_quantization_result = inverse_quantization_result.copy().astype(np.float64)
    IDCT_result = np.zeros(inverse_quantization_result.shape, dtype=inverse_quantization_result.dtype)
    IDCT_row, IDCT_col = IDCT_result.shape

    for y in range(IDCT_row):
        for x in range(IDCT_col):
            for v in range(n):
                for u in range(n):
                    IDCT_result[y][x] += inverse_quantization_result[v][u] * C(v, n) * C(u, n) * np.cos(((2 * y + 1) * v * np.pi) / (2 * n)) * np.cos(
                        ((2 * x + 1) * u * np.pi) / (2 * n))

    return np.round(IDCT_result).astype(np.int64)


def zigzag_scanning(quantization_result):
    quantization_row, quantization_col = quantization_result.shape
    quantization_result_size = quantization_row * quantization_col

    scanning_result = np.zeros(quantization_result_size, dtype=np.object_)
    iter_row = 1
    iter_col = -1
    direction = 1 # 1이면 오른쪽 대각선 위로, 0이면 왼쪽 아래 대각선 의미

    for i in range(quantization_result_size):
        if direction == 1:
            iter_row -= 1
            iter_col += 1

            if not (0 <= iter_row < quantization_row):
                iter_row += 1
                direction = 0
            elif not (0 <= iter_col < quantization_col):
                iter_row += 2
                iter_col -= 1
                direction = 0

        elif direction == 0:
            iter_row += 1
            iter_col -= 1

            if not (0 <= iter_row < quantization_row) and not (0 <= iter_col < quantization_col):
                iter_row -= 1
                iter_col += 2
                direction = 1
            if not (0 <= iter_row < quantization_row):
                iter_row -= 1
                iter_col += 2
                direction = 1
            elif not (0 <= iter_col < quantization_col):
                iter_col += 1
                direction = 1

        scanning_result[i] = quantization_result[iter_row][iter_col]

    EOB_idx = 0
    for i in range(len(scanning_result) - 1, -1, -1):
        if scanning_result[i] != 0:
            EOB_idx = i + 1
            break

    if EOB_idx != len(scanning_result):
        scanning_result = scanning_result[:EOB_idx + 1]
        scanning_result[EOB_idx] = 'EOB'

    return scanning_result


def inverse_zigzag_scanning(compressed_block, n=8):
    inverse_scanning_result = np.zeros((n, n), dtype=np.int64)
    iter_row = 1
    iter_col = -1
    direction = 1  # 1이면 오른쪽 대각선 위로, 0이면 왼쪽 아래 대각선 의미

    for i in range(len(compressed_block) - 1):
        if direction == 1:
            iter_row -= 1
            iter_col += 1

            if not (0 <= iter_row < n):
                iter_row += 1
                direction = 0
            elif not (0 <= iter_col < n):
                iter_row += 2
                iter_col -= 1
                direction = 0

        elif direction == 0:
            iter_row += 1
            iter_col -= 1

            if not (0 <= iter_row < n) and not (0 <= iter_col < n):
                iter_row -= 1
                iter_col += 2
                direction = 1
            if not (0 <= iter_row < n):
                iter_row -= 1
                iter_col += 2
                direction = 1
            elif not (0 <= iter_col < n):
                iter_col += 1
                direction = 1

        inverse_scanning_result[iter_row][iter_col] = compressed_block[i]

    return inverse_scanning_result


def residual(compressed_blocks, img_shape, n=8):
    compressed_img = np.empty(len(compressed_blocks), dtype=np.object_)
    compressed_img[0] = compressed_blocks[0].copy()
    img_row, img_col = img_shape
    block_count_col = img_col // n

    for i in range(1, len(compressed_blocks)):
        cur_block = compressed_blocks[i].copy()
        if i % block_count_col == 0:
            adj_top_block = compressed_blocks[i - block_count_col]
            trans_end_idx = min(len(cur_block), len(adj_top_block)) - 1

            if trans_end_idx + 1 == len(cur_block):
                trans_end_idx -= 1

            for j in range(trans_end_idx + 1):
                cur_block[j] = cur_block[j] if adj_top_block[j] == 'EOB' else cur_block[j] - adj_top_block[j]
        else:
            adj_left_block = compressed_blocks[i - 1]
            trans_end_idx = min(len(cur_block), len(adj_left_block)) - 1

            if trans_end_idx + 1 == len(cur_block):
                trans_end_idx -= 1

            for j in range(trans_end_idx + 1):
                cur_block[j] = cur_block[j] if adj_left_block[j] == 'EOB' else cur_block[j] - adj_left_block[j]

        compressed_img[i] = cur_block

    return compressed_img


def inverse_residual(compressed_img, img_shape, n=8):
    inverse_residual_result = np.empty(len(compressed_img), dtype=np.object_)
    inverse_residual_result[0] = compressed_img[0].copy()

    img_row, img_col = img_shape
    block_count_col = img_col // n

    for i in range(1, len(compressed_img)):
        cur_block = compressed_img[i]
        if i % block_count_col == 0:
            adj_top_block = compressed_img[i - block_count_col]
            trans_end_idx = min(len(cur_block), len(adj_top_block)) - 1

            if trans_end_idx + 1 == len(cur_block):
                trans_end_idx -= 1

            for j in range(trans_end_idx + 1):
                cur_block[j] = cur_block[j] if adj_top_block[j] == 'EOB' else cur_block[j] + adj_top_block[j]
        else:
            adj_left_block = compressed_img[i - 1]
            trans_end_idx = min(len(cur_block), len(adj_left_block)) - 1

            if trans_end_idx + 1 == len(cur_block):
                trans_end_idx -= 1

            for j in range(trans_end_idx + 1):
                cur_block[j] = cur_block[j] if adj_left_block[j] == 'EOB' else cur_block[j] + adj_left_block[j]

        inverse_residual_result[i] = cur_block

    return inverse_residual_result


def Encoding(input_img, matrix):
    blocks = img2blocks(input_img)
    compressed_blocks = np.empty(len(blocks), dtype=np.object_)

    for i in range(len(blocks)):
        block = blocks[i]
        block = block.astype(np.int64)
        subtract_result = block - 128
        forward_DCT = DCT(subtract_result)
        quantization_result = np.round(forward_DCT / matrix).astype(np.int64)
        scanning_result = zigzag_scanning(quantization_result)
        compressed_blocks[i] = scanning_result

    compressed_img = residual(compressed_blocks, input_img.shape)

    return np.array(compressed_img, dtype=object), input_img.shape


def Decoding(compressed_img, img_shape, matrix):
    inverse_residual_result = inverse_residual(compressed_img, img_shape)
    blocks = []

    for i in range(len(inverse_residual_result)):
        block = inverse_residual_result[i]
        inverse_scanning_result = inverse_zigzag_scanning(block)
        inverse_quantization_result = inverse_scanning_result * matrix
        IDCT_result = IDCT(inverse_quantization_result)
        add_result = IDCT_result + 128
        blocks.append(add_result)

    decompressed_img = blocks2img(np.array(blocks), img_shape)
    return decompressed_img

def main():
    # example_block = np.array([
    #     [52, 55, 61, 66, 70, 61, 64, 73],
    #     [63, 59, 66, 90, 109, 85, 69, 72],
    #     [62, 59, 68, 113, 144, 104, 66, 73],
    #     [63, 58, 71, 122, 154, 106, 70, 69],
    #     [67, 61, 68, 104, 126, 88, 68, 70],
    #     [79, 65, 60, 70, 77, 68, 58, 75],
    #     [85, 71, 64, 59, 55, 61, 65, 83],
    #     [87, 79, 69, 68, 65, 76, 78, 94]
    # ], np.float64)
    #
    # example_block = np.array([
    #     [52, 55, 61, 66, 70, 61, 64, 73, 52, 55, 61, 66, 70, 61, 64, 73],
    #     [63, 59, 66, 90, 109, 85, 69, 72, 52, 55, 61, 66, 70, 61, 64, 73],
    #     [62, 59, 68, 113, 144, 104, 66, 73, 52, 55, 61, 66, 70, 61, 64, 73],
    #     [63, 58, 71, 122, 154, 106, 70, 69, 52, 55, 61, 66, 70, 61, 64, 73],
    #     [67, 61, 68, 104, 126, 88, 68, 70, 52, 55, 61, 66, 70, 61, 64, 73],
    #     [79, 65, 60, 70, 77, 68, 58, 75, 52, 55, 61, 66, 70, 61, 64, 73],
    #     [85, 71, 64, 59, 55, 61, 65, 83, 52, 55, 61, 66, 70, 61, 64, 73],
    #     [87, 79, 69, 68, 65, 76, 78, 94, 52, 55, 61, 66, 70, 61, 64, 73],
    #     [52, 55, 61, 66, 70, 61, 64, 73, 52, 55, 61, 66, 70, 61, 64, 73],
    #     [63, 59, 66, 90, 109, 85, 69, 72, 52, 55, 61, 66, 70, 61, 64, 73],
    #     [62, 59, 68, 113, 144, 104, 66, 73, 52, 55, 61, 66, 70, 61, 64, 73],
    #     [63, 58, 71, 122, 154, 106, 70, 69, 52, 55, 61, 66, 70, 61, 64, 73],
    #     [67, 61, 68, 104, 126, 88, 68, 70, 52, 55, 61, 66, 70, 61, 64, 73],
    #     [79, 65, 60, 70, 77, 68, 58, 75, 52, 55, 61, 66, 70, 61, 64, 73],
    #     [85, 71, 64, 59, 55, 61, 65, 83, 52, 55, 61, 66, 70, 61, 64, 73],
    #     [87, 79, 69, 68, 65, 76, 78, 94, 52, 55, 61, 66, 70, 61, 64, 73]
    # ], np.float64)

    original_img = cv2.imread('caribou.png', cv2.IMREAD_GRAYSCALE)

    scale = 10

    Q = Quantization_matrix(scale=scale)
    compressed_img, input_img_shape = Encoding(input_img=original_img, matrix=Q)

    np.save('compressed_img', compressed_img)
    np.save('img_shape', input_img_shape)

    compressed = np.load('compressed_img.npy', allow_pickle=True)
    img_shape = np.load('img_shape.npy')

    decompressed_img = Decoding(compressed, img_shape, matrix=Q)

    cv2.imwrite('decompressed_img_'+str(scale)+'.png', decompressed_img)
    cv2.imwrite('difference_'+str(scale)+'.png', (original_img-decompressed_img + 128))

if __name__ == '__main__':
    main()