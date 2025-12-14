import asyncio
import os
from datetime import datetime
from dotenv import load_dotenv
import memray

from src.image_service import center_subject_with_padding, download_image, remove_background, slice_image

load_dotenv()

async def process_image(source: str):
    # 臨時文件列表，用於最後清理
    temp_files = []

    try:
        # 1. 下載圖片（臨時文件）
        base_image_path = await download_image(source)
        temp_files.append(base_image_path)

        # 2. 去背（臨時文件）
        removed_bg_path = remove_background(base_image_path, tolerance=50, dilate_pixels=3)
        # 已經處理完 base_image_path，可以刪除
        if os.path.exists(base_image_path):
            os.remove(base_image_path)
            temp_files.remove(base_image_path)

        temp_files.append(removed_bg_path)

        # 3. 切片（臨時文件列表）
        sliced_image_paths = slice_image(removed_bg_path)
        # 已經處理完 removed_bg_path，可以刪除
        if os.path.exists(removed_bg_path):
            os.remove(removed_bg_path)
            temp_files.remove(removed_bg_path)

        temp_files.extend(sliced_image_paths)

        # 4. 保存到 static 目錄（最終文件，不是臨時文件）
        static_dir = "static"
        final_paths = []

        for (i, img_path) in enumerate(sliced_image_paths):
            center_image_path = center_subject_with_padding(img_path, output_dir=static_dir)
            final_paths.append(center_image_path)

            # 處理完這個切片後立即刪除
            if os.path.exists(img_path):
                os.remove(img_path)
                temp_files.remove(img_path)

        return final_paths

    finally:
        # 清理所有臨時文件
        for temp_file in temp_files:
            try:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
            except Exception as e:
                print(f"Failed to remove temp file {temp_file}: {e}")
    
    


async def main():
    await process_image(os.getenv("SOURCE"))


if __name__ == "__main__":
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    memray_output = f"memray_output_{timestamp}.bin"

    with memray.Tracker(memray_output):
        asyncio.run(main())
