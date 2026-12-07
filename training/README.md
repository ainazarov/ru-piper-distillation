# Дообучение Piper/VITS

В основе модели — однодикторный русский Piper `ru_RU-denis-medium` из библиотеки OHF-Voice. VITS связывает текстовый и акустический энкодеры нормализующим потоком, а декодер восстанавливает звуковую волну. При дообучении энкодер текста и предиктор длительностей зафиксированы, чтобы сохранить русское произношение базовой модели. Поток и декодер адаптируются к тембру целевого диктора. [Скрипт обучения](train.py) · [Исходный чекпоинт Denis](https://huggingface.co/datasets/rhasspy/piper-checkpoints/tree/4ebfd2ed5d063846ae62b6f92b855f719a2b3d53/ru/ru_RU/denis/medium)

| Параметр | Значение |
|---|---|
| Обучение и валидация | 413 и 16 фраз соответственно, манифесты заданы раздельно |
| Эпохи, батч, seed | 28 эпох, 6 фраз в батче, seed 112 |
| Сегмент аудио | 8192 отсчёта при 22 050 Гц, около 0,37 с |
| Оптимизатор | AdamW, начальный шаг генератора 0,00005, дискриминатора 0,000025 |
| Изменение шага | Экспоненциальное уменьшение до 35% начального значения |
| Вычисления | Tesla V100, FP32, Python 3.11.10 |

## Подготовка среды

Команды выполняются из корня репозитория на Linux. Распакуйте корпус и запустите его проверку. Для сборки Piper нужны CUDA-совместимый PyTorch, компилятор C/C++, CMake и Ninja. На V100 сборка PyTorch должна поддерживать `sm_70`. [Инструкция по корпусу](../dataset/README.md) · [Версии библиотек и хеши весов](../results/training.json)

```sh
python -m pip install 'scikit-build<1' 'lightning==2.4.0' 'torchmetrics==1.6.1' 'librosa==0.10.2.post1' 'numpy==1.26.4' 'onnx==1.17.0' 'onnxruntime==1.31.1' 'scipy==1.15.2' 'soundfile==0.13.1' 'pysilero-vad==2.1.1' 'Cython==3.3.1' matplotlib requests
git clone https://github.com/OHF-Voice/piper1-gpl.git piper-src
git -C piper-src checkout 10880972db9e0aca101fed350eadf8f49deefe9f
(cd piper-src && python -m pip install -e '.[train]' && ./build_monotonic_align.sh && python setup.py build_ext --inplace)
python training/compare_parents.py --checkpoint denis
```

Последняя команда загружает начальные веса и конфигурацию Denis в `parents/denis/`. Тренер проверяет контрольную сумму чекпоинта и берёт из конфигурации карту русских фонем.

## Запуск и графики

Используйте новый каталог `replay/`. В него записываются чекпоинт, ONNX с конфигурацией и история по эпохам.

```sh
CUDA_LAUNCH_BLOCKING=1 python training/train.py --parent denis --epochs 28 --batch 6 --segment 8192 --freeze text_duration --seed 112 --save-epochs 2 5 10 18 28 --output-dir replay
python training/plot_training.py --results replay/results
```

Ошибка восстановления mel-спектрограммы на 16 валидационных фразах составляла 0,616 у исходного Denis, 0,447 после первой эпохи и 0,371 на 27-й. На тех же двух эпохах потеря генератора на обучении снизилась с 45,52 до 33,72. Минимум валидационной mel-ошибки получен на эпохе 27, и веса этой эпохи вошли в релиз. Разборчивость и тембр оценены отдельно на 100 новых текстах. [Графики обучения](../results/training.png) · [История по эпохам](../results/history.jsonl) · [Оценка на тесте](../evaluation/README.md)

## Проверка на валидации и экспорт

Чтобы повторить выбор весов по WER и сходству на 16 валидационных текстах, укажите локальный WAV целевого диктора. Окружение `.venv-eval` используется для Whisper и WeSpeaker, а сам скрипт выбора запускается из окружения обучения. Итоговый параметр длительности `length_scale` равен 1. [Результат выбора](../results/development.json)

```sh
python3.11 -m venv .venv-eval
.venv-eval/bin/python -m pip install -r evaluation/requirements.txt
.venv-eval/bin/python evaluation/prepare_models.py
python training/select_snapshots.py --work replay --evaluation evaluation --assets assets/evaluation --reference /path/to/development.wav --validation data/validation.jsonl --eval-python .venv-eval/bin/python
(cd replay && python ../training/verify_export.py)
```

Последняя команда заново строит ONNX из `models/voice.ckpt` и сверяет его SHA-256 с сохранённым результатом. [Проверка экспорта](../results/export_check.json) · [Готовые веса](../models/README.md)
