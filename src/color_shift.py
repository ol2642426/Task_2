import cv2
import numpy as np
import argparse

def refined_transform(image_path, mode):
    img = cv2.imread(image_path)
    if img is None: return "Файл не найден"

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)

    # Осень
    if mode == 'a':
        # 1. Точное выделение зелени (от темно-зеленого до салатового)
        mask = cv2.inRange(h, 35, 90)
        
        # 2. Целевой тон: Желтый/Золотой в OpenCV это ~25-35.
        h[mask > 0] = 25   
    # Лето
    elif mode == 's':
        # 1. Собираем маску для ВСЕХ осенних цветов (красный + оранжевый + желтый)
        mask_red1 = cv2.inRange(h, 0, 15)    # Красный/Оранжевый
        mask_yellow = cv2.inRange(h, 15, 35) # Желтый
        mask_red2 = cv2.inRange(h, 160, 180) # Пурпурно-красный
        
        full_mask = cv2.bitwise_or(mask_red1, mask_yellow)
        full_mask = cv2.bitwise_or(full_mask, mask_red2)
        
        # 2. Целевой тон: Сочный зеленый (~60-70)
        h[full_mask > 0] = 60
        

    # Сглаживание маски для естественности
    mask_final = cv2.GaussianBlur(full_mask if mode == 's' else mask, (11, 11), 0) / 255.0

    # Сборка
    h = np.clip(h, 0, 180)
    s = np.clip(s, 0, 255)
    v = np.clip(v, 0, 255)
    
    hsv_modified = cv2.merge([h, s, v]).astype(np.uint8)
    img_modified = cv2.cvtColor(hsv_modified, cv2.COLOR_HSV2BGR)

    # Финальное наложение через маску
    res = img.copy()
    for i in range(3):
        res[:,:,i] = img[:,:,i] * (1 - mask_final) + img_modified[:,:,i] * mask_final

    return res

if __name__ == "__main__":
    parser.add_argument("-i", "--input", required=True, help="Путь к файлу")
    parser.add_argument("-t", "--type", required=True, help="Тип пробразования: s - summer, a = autumn")
    parser.add_argument("-o", "--output", default="Result.jpg", help="Путь к выходному файлу")
    
    args = parser.parse_args()

    if os.path.exists(args.input):
        print(f"Обработка файла: {args.input}")
        res_autumn = refined_transform(args.input, mode=args.type)
        cv2.imwrite(args.output, res_autumn)
        print(f"Готово! Результаты сохранены в: {args.output}")
    else:
        print(f"Ошибка: Файл {args.input} не найден.")
