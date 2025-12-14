from typing import Optional
from PIL import Image
import numpy as np
import tempfile
import os
from pathlib import Path
import uuid

from src.http_client import HttpClient, close_global_client

async def download_image(url: str) -> str:
    try:
        async with HttpClient() as client:
            image_path = await client.download_image_to_file(url)
            
        return image_path
    finally:
        await close_global_client()

def get_background_color(img_array) -> tuple:
    """取得圖片左上角的背景色

    Args:
        path: 圖片檔案路徑

    Returns:
        RGBA 色值 tuple
    """
    
    return tuple(img_array[0, 0])

def remove_background(
    path: str, tolerance: int = 50, dilate_pixels: int = 2) -> str:
    """移除圖片背景

    Args:
        path: 圖片檔案路徑
        tolerance: 容差值，預設 50
        dilate_pixels: 膨脹像素數，讓背景往內擴張以吃掉邊緣殘色，預設 2

    Returns:
        去背後的圖片臨時檔案路徑
    """
    img = Image.open(path)
    img_array = np.array(img)

    bg_color = get_background_color(img_array)

    # 找出與背景色相似的像素（使用容差範圍），設定為透明
    # 計算每個像素與背景色的差異
    diff = np.abs(img_array[:, :, :3].astype(np.int16) - np.array(bg_color[:3], dtype=np.int16))
    # 如果 RGB 三個通道的差異都在容差範圍內，則視為背景
    mask = np.all(diff <= tolerance, axis=2)

    # 對背景 mask 做膨脹操作，往內擴張吃掉邊緣殘色
    if dilate_pixels > 0:
        mask = _dilate_mask(mask, dilate_pixels)

    # 建立 RGBA array（最後才轉換以節省記憶體）
    if img_array.shape[2] == 3:  # RGB
        # 添加 alpha channel，預設為不透明
        img_array = np.dstack([img_array, np.ones((img_array.shape[0], img_array.shape[1]), dtype=np.uint8) * 255])

    # 將背景設為透明
    img_array[mask, 3] = 0

    # 轉回 PIL Image
    result_img = Image.fromarray(img_array, 'RGBA')

    # 關閉原始圖片以釋放資源
    img.close()

    # 保存到臨時文件
    fd, temp_path = tempfile.mkstemp(suffix='.png')
    try:
        result_img.save(temp_path, format='PNG')
    finally:
        os.close(fd)

    return temp_path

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


def center_subject_with_padding(image_path: str, padding: int = 15, output_dir: Optional[str] = None) -> str:
    """將圖片主體摳下來後放在透明背景的正中央，每邊留有指定的距離

    Args:
        image_path: 圖片檔案路徑
        padding: 每邊的距離，預設 15px
        output_dir: 輸出目錄，如果為 None 則保存到臨時文件

    Returns:
        處理後的圖片檔案路徑
    """
    # 讀取圖片
    img = Image.open(image_path)
    img_array = np.array(img)

    # 獲取背景色並去背
    bg_color = get_background_color(img_array)

    # 計算背景 mask
    diff = np.abs(img_array[:, :, :3].astype(np.int16) - np.array(bg_color[:3], dtype=np.int16))
    bg_mask = np.all(diff <= 50, axis=2)  # 背景為 True

    # 建立 RGBA array
    if img_array.shape[2] == 3:  # RGB
        img_array = np.dstack([img_array, np.ones((img_array.shape[0], img_array.shape[1]), dtype=np.uint8) * 255])

    # 將背景設為透明
    img_array[bg_mask, 3] = 0

    # 找到主體的邊界框（非透明區域）
    fg_mask = ~bg_mask  # 前景為 True
    rows = np.any(fg_mask, axis=1)
    cols = np.any(fg_mask, axis=0)

    if not rows.any() or not cols.any():
        # 如果沒有找到主體，返回原圖
        img.close()
        return image_path

    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]

    # 裁切主體
    subject = img_array[y_min:y_max+1, x_min:x_max+1]

    # 創建新畫布（主體大小 + 每邊 padding）
    new_height = subject.shape[0] + 2 * padding
    new_width = subject.shape[1] + 2 * padding
    canvas = np.zeros((new_height, new_width, 4), dtype=np.uint8)

    # 將主體貼到正中央
    canvas[padding:padding+subject.shape[0], padding:padding+subject.shape[1]] = subject

    # 轉回 PIL Image
    result_img = Image.fromarray(canvas, 'RGBA')

    # 關閉原始圖片
    img.close()

    # 保存文件
    if output_dir is not None:
        # 確保輸出目錄存在
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # 生成唯一的檔案名
        filename = f"{uuid.uuid4().hex}.png"
        save_path = str(output_path / filename)
        result_img.save(save_path, format='PNG')
    else:
        # 保存到臨時文件
        fd, save_path = tempfile.mkstemp(suffix='.png')
        try:
            result_img.save(save_path, format='PNG')
        finally:
            os.close(fd)

    return save_path


def slice_image(
    image_path: str, rows: int = 4, cols: int = 4) -> list[str]:
    """切片圖片並保存到臨時文件

    Args:
        image_path: 圖片檔案路徑
        rows: 垂直切片數量，預設 4
        cols: 水平切片數量，預設 4

    Returns:
        切片後的圖片臨時檔案路徑列表
    """
    # 從路徑讀取圖片
    img = Image.open(image_path)
    w, h = img.size
    slice_w = w // cols  # 每個切片的寬度
    slice_h = h // rows  # 每個切片的高度

    sliced_paths = []
    for r in range(rows):
        for c in range(cols):
            left = c * slice_w
            top = r * slice_h
            right = left + slice_w
            bottom = top + slice_h

            # 裁切圖片
            crop = img.crop((left, top, right, bottom))

            # 保存到臨時文件
            fd, temp_path = tempfile.mkstemp(suffix='.png')
            try:
                crop.save(temp_path, format="PNG")
            finally:
                os.close(fd)

            sliced_paths.append(temp_path)

    # 關閉原始圖片以釋放資源
    img.close()

    return sliced_paths
