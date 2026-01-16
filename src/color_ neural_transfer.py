import os
import torch
from options.test_options import TestOptions
from data import create_dataset
from models import create_model
from util.util import tensor2im
from PIL import Image
import argparse

def run_cyclegan(img_path, mode='summer2autumn'):
    # 1. Настройка параметров
    opt = TestOptions().parse()  # Получаем базовые настройки
    opt.num_threads = 0
    opt.batch_size = 1
    opt.serial_batches = True
    opt.no_flip = True
    opt.display_id = -1
    
    # Укажите путь к вашей обученной модели
    opt.name = 'maple_cyclegan' 
    opt.model = 'cycle_gan'
    
    # 2. Инициализация модели
    model = create_model(opt)
    model.setup(opt)
    
    # 3. Подготовка изображения
    input_img = Image.open(img_path).convert('RGB')
    
    # Здесь мы делаем ресайз до 256x256, тензор и нормализацию
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    input_tensor = transform(input_img).unsqueeze(0)

    # 4. Прогон через нейросеть
    model.set_input({'A': input_tensor, 'A_paths': [img_path], 
                     'B': input_tensor, 'B_paths': [img_path]})
    model.test()
    
    # Получаем результат
    visuals = model.get_current_visuals()
    
    # Если мы идем из лета в осень (A -> B), берем 'fake_B'
    # Если из осени в лето (B -> A), берем 'fake_A'
    res_key = 'fake_B' if mode == 'summer2autumn' else 'fake_A'
    result_img = tensor2im(visuals[res_key])
    
    return result_img


if __name__ == "__main__":
    parser.add_argument("-i", "--input", required=True, help="Путь к файлу")
    parser.add_argument("-o", "--output", default="output_decrypted.xlsx", help="Путь к выходному файлу")
    
    args = parser.parse_args()

    if os.path.exists(args.input):
        print(f"Обработка файла: {args.input}")
        final_image = run_cyclegan(args.input, mode='summer2autumn')
        Image.fromarray(final_image).save(args.output)
        print(f"Готово! Результаты сохранены в: {args.output}")
    else:
        print(f"Ошибка: Файл {args.input} не найден.")
