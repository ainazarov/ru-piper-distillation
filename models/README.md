# Веса Piper и синтез речи

Для синтеза на CPU нужны `voice.onnx` и `voice.onnx.json` в одной папке. Подготовленный чекпоинт `voice.ckpt` содержит обученные веса PyTorch для продолжения обучения и повторного экспорта. Синтезатор выдаёт моно WAV при 22 050 Гц.

| Файл | Размер, байт | SHA-256 |
|---|---:|---|
| [Модель ONNX](../../../releases/download/v1.0/voice.onnx) | 63 522 225 | `1f1092ae5355dab8f78c8fbb6ef395a6e0cb768e3ee04a147683a608792dc0f6` |
| [Конфигурация ONNX](../../../releases/download/v1.0/voice.onnx.json) | 5 470 | `c8e3e823313d58b9fe4c398ad10049e712aa012cd47a5ca98486139e2879dff8` |
| [Чекпоинт PyTorch](../../../releases/download/v1.0/voice.ckpt) | 283 078 515 | `738c53eeef3623ff36dbe716f8eb0f770f17dfbf2dfdd76d6c32e59c99ac9c12` |

## Синтез нового текста

Выполните команды из корня репозитория в Python 3.11. Для загрузки из закрытого релиза нужен авторизованный GitHub CLI или переменная `GH_TOKEN` либо `GITHUB_TOKEN` с правом чтения содержимого репозитория. Загрузчик сверяет SHA-256 каждого файла. В комплекте для сдачи веса уже находятся в `models/`.

```sh
python fetch_models.py
python -m pip install piper-tts==1.8.0
python -m piper -m models/voice.onnx -f demo.wav "Над рекой поднимается утренний туман."
```

Загрузчик определяет репозиторий по Git `origin` или через `gh repo view`. При запуске вне клона укажите `python fetch_models.py --repo OWNER/REPOSITORY` либо задайте `GH_REPO`. В конфигурации итоговой модели `length_scale=1.0`, `noise_scale=0.5` и `noise_w=0.333`.

## Загрузка чекпоинта и проверка экспорта

```sh
python fetch_models.py --checkpoint
python fetch_models.py --checkpoint --verify-only
```

Вторая команда проверяет три локальных файла. В окружении обучения команда `python training/verify_export.py` заново строит ONNX из PyTorch и сравнивает хеши. Для опубликованного чекпоинта графы совпали побайтно. [Протокол проверки](../results/export_check.json) · [Подготовка обучающего окружения](../training/README.md)

## Базовая модель для сравнения

Исходная модель — русский голос Denis. Переключатель `--base` загружает файлы для инференса, `--base-checkpoint` добавляет исходный обучаемый чекпоинт размером 849 329 588 байт. Для запуска тренера команда `python training/compare_parents.py --checkpoint denis` размещает начальные веса и конфигурацию в `parents/denis/`. [Карточка базового голоса](https://huggingface.co/rhasspy/piper-voices/blob/b9110752e0ab85cfcf6fc4606b9a08df4c5c1c25/ru/ru_RU/denis/medium/MODEL_CARD) · [Исходный чекпоинт](https://huggingface.co/datasets/rhasspy/piper-checkpoints/tree/4ebfd2ed5d063846ae62b6f92b855f719a2b3d53/ru/ru_RU/denis/medium)

```sh
python fetch_models.py --base
python -m piper -m models/base.onnx -f baseline.wav "Над рекой поднимается утренний туман."
python fetch_models.py --base-checkpoint
```
