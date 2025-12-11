from PIL import Image
import numpy as np
from io import BytesIO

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

def add_white_border_to_object(source: Image.Image, border_pixels: int = 3) -> Image.Image:
    """在物件邊緣加上白色描邊

    Args:
        source: PIL Image (RGBA)
        border_pixels: 描邊寬度（像素），預設 3

    Returns:
        加上白色描邊的 PIL Image (RGBA)
    """
    # 確保是 RGBA 模式
    if source.mode != 'RGBA':
        source = source.convert('RGBA')

    img_array = np.array(source)

    # 取得 alpha channel，找出前景物件
    alpha = img_array[:, :, 3]
    foreground_mask = alpha > 0

    # 對前景做膨脹，得到擴張後的區域
    dilated_foreground = _dilate_mask(foreground_mask, border_pixels)

    # 創建新的圖像陣列
    result = np.zeros_like(img_array)

    # 在膨脹後的區域填充白色（作為描邊）
    result[dilated_foreground] = [255, 255, 255, 255]

    # 把原圖疊加上去（前景物件會蓋住白色描邊）
    result[foreground_mask] = img_array[foreground_mask]

    return Image.fromarray(result, 'RGBA')

def slice_image(source, size: tuple = (4, 4)) -> list[bytes]:
    """切片圖片

    Args:
        source: 可以是檔案路徑 (str) 或 bytes
        size: 切片尺寸 (rows, cols)

    Returns:
        切片後的圖片 bytes 列表
    """
    img = load_image(source)
    width, height = img.size

    # 計算每個切片的大小
    rows, cols = size
    slice_width = width // cols
    slice_height = height // rows

    slices = []
    for row in range(rows):
        for col in range(cols):
            # 計算切片的座標
            left = col * slice_width
            top = row * slice_height
            right = left + slice_width
            bottom = top + slice_height

            # 裁切圖片
            slice_img = img.crop((left, top, right, bottom))

            # 轉成 bytes
            buffer = BytesIO()
            slice_img.save(buffer, format='PNG')
            slices.append(buffer.getvalue())

    return slices

def rewrite_border(source, border_size: int = 10, color: tuple = (255, 255, 255)) -> bytes:
    """在圖片四周加上邊框

    Args:
        source: 可以是檔案路徑 (str) 或 bytes
        border_size: 邊框寬度
        color: 邊框顏色 RGB tuple

    Returns:
        加上邊框後的圖片 bytes
    """
    from PIL import ImageDraw

    img = load_image(source)
    draw = ImageDraw.Draw(img)
    width, height = img.size

    # 畫上邊框（上、下、左、右）
    # 上邊框
    draw.rectangle([0, 0, width, border_size], fill=color)
    # 下邊框
    draw.rectangle([0, height - border_size, width, height], fill=color)
    # 左邊框
    draw.rectangle([0, 0, border_size, height], fill=color)
    # 右邊框
    draw.rectangle([width - border_size, 0, width, height], fill=color)

    # 轉成 bytes
    buffer = BytesIO()
    img.save(buffer, format='PNG')
    return buffer.getvalue()
