from src.image_service import load_image, get_background_color, remove_background, add_white_border_to_object, slice_image, rewrite_border

def process_image(image_path: str, tolerance: int = 30, white_border: int = 3):
    img = load_image(image_path)
    bg_color = get_background_color(img)

    # 移除背景
    result_img = remove_background(img, bg_color, tolerance=tolerance, dilate_pixels=5)

    # 儲存處理後的圖片
    result_img.save("output.png", format='PNG')

    print(f"處理完成！圖片已儲存至 output.png")

def main():
    process_image("base_image.png")


if __name__ == "__main__":
    main()
