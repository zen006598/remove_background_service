from PIL import Image
import numpy as np
from io import BytesIO

import numpy as np
import cv2

def load_image(source) -> Image.Image:
    """載入圖片並轉換為 PIL Image，不落地

    Args:
        source: 可以是檔案路徑 (str)、bytes 或 PIL Image

    Returns:
        PIL Image 對象
    """
    if isinstance(source, Image.Image):
        return source
    elif isinstance(source, bytes):
        return Image.open(BytesIO(source))
    elif isinstance(source, str):
        return Image.open(source)
    else:
        raise ValueError("source 必須是檔案路徑 (str)、bytes 或 PIL Image")

def get_background_color(source: Image.Image) -> tuple:
    """取得圖片左上角的背景色

    Args:
        source: 可以是檔案路徑 (str) 或 bytes

    Returns:
        RGBA 色值 tuple
    """

    # 確保圖片是 RGBA 模式
    if source.mode != 'RGBA':
        source = source.convert('RGBA')

    img_array = np.array(source)
    background_color = tuple(img_array[0, 0])
    return background_color

def remove_background(source: Image.Image, bg_color, tolerance: int = 50, dilate_pixels: int = 2) -> Image.Image:
    """移除圖片背景

    Args:
        source: PIL Image
        bg_color: 背景色 RGB 或 RGBA tuple
        tolerance: 容差值，預設 50
        dilate_pixels: 膨胀像素數，讓背景往內擴張以吃掉邊緣殘色，預設 2

    Returns:
        去背後的 PIL Image (RGBA)
    """
    img_array = np.array(source)

    # 建立 alpha channel
    if source.mode == 'RGB':
        img_array = np.dstack([img_array, np.ones((img_array.shape[0], img_array.shape[1]), dtype=np.uint8) * 255])

    # 找出與背景色相似的像素（使用容差範圍），設定為透明
    # 計算每個像素與背景色的差異
    diff = np.abs(img_array[:, :, :3].astype(np.int16) - np.array(bg_color[:3], dtype=np.int16))
    # 如果 RGB 三個通道的差異都在容差範圍內，則視為背景
    mask = np.all(diff <= tolerance, axis=2)

    # 對背景 mask 做膨胀操作，往內擴張吃掉邊緣殘色
    if dilate_pixels > 0:
        mask = _dilate_mask(mask, dilate_pixels)

    img_array[mask, 3] = 0

    # 轉回 PIL Image
    result_img = Image.fromarray(img_array, 'RGBA')
    return result_img

def _dilate_mask(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """對 mask 做膨胀操作（純 NumPy 實現）

    Args:
        mask: 布林陣列
        iterations: 膨胀次數

    Returns:
        膨胀後的 mask
    """
    dilated = mask.copy()

    for _ in range(iterations):
        # 創建一個暫存的 mask
        temp = dilated.copy()

        # 8 方向膨胀（上、下、左、右、四個對角線）
        # 上
        temp[:-1, :] |= dilated[1:, :]
        # 下
        temp[1:, :] |= dilated[:-1, :]
        # 左
        temp[:, :-1] |= dilated[:, 1:]
        # 右
        temp[:, 1:] |= dilated[:, :-1]
        # 左上
        temp[:-1, :-1] |= dilated[1:, 1:]
        # 右上
        temp[:-1, 1:] |= dilated[1:, :-1]
        # 左下
        temp[1:, :-1] |= dilated[:-1, 1:]
        # 右下
        temp[1:, 1:] |= dilated[:-1, :-1]

        dilated = temp

    return dilated
