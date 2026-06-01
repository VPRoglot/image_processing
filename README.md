# 🎬 Анализатор видео - Система контроля содержимого

Веб-приложение для анализа видео на предмет запрещённого контента с использованием локальных ИИ моделей.

## 🎯 Функции

- ✅ **Обнаружение наготы** - использует модель классификации NSFW
- ✅ **Поиск алкоголя** - детектирует бутылки, стаканы и другие емкости
- ✅ **Детектирование оружия** - обнаруживает оружие в видео
- ✅ **Извлечение кадров** - автоматическая нарезка видео на кадры
- ✅ **Веб-интерфейс** - красивый и удобный UI
- ✅ **Отслеживание прогресса** - real-time обновления статуса анализа
- ✅ **Локальные модели** - работает без интернета

## 📋 Системные требования

### Минимальные:
- Python 3.8+
- 4 GB RAM
- 5 GB свободного места на диске
- CPU: Intel i5 или AMD Ryzen 5

### Рекомендуемые:
- Python 3.10+
- 8 GB RAM+
- GPU: NVIDIA RTX 2060 или лучше (опционально, для ускорения)
- SSD 10+ GB

## 🚀 Установка

### 1. Клонирование и подготовка

```bash
# Создание папки проекта
mkdir video-analyzer
cd video-analyzer

# Создание виртуального окружения (рекомендуется)
python -m venv venv

# Активация виртуального окружения
# На Windows:
venv\Scripts\activate
# На macOS/Linux:
source venv/bin/activate
```

### 2. Установка зависимостей

```bash
# Установка требуемых пакетов
pip install --upgrade pip
pip install -r requirements.txt

# Если используется GPU (CUDA):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 3. Структура проекта

```
video-analyzer/
├── app.py                  # Основное Flask приложение
├── index.html             # Фронтенд (React)
├── requirements.txt       # Зависимости Python
├── README.md             # Этот файл
├── uploads/              # Папка для загруженных видео (создается автоматически)
├── results/              # Папка с результатами анализа (создается автоматически)
└── static/               # Статические файлы (создается при запуске)
```

### 4. Запуск приложения

```bash
# Из папки проекта
python app.py
```

Приложение будет доступно по адресу: **http://localhost:5000**

## 📱 Использование

Итоговый сценарий соответствует формулировке: загрузили файл -> распознали объекты -> обработали результаты -> сформировали итоговый отчет.


### Веб-интерфейс

1. **Загрузка видео**
   - Нажмите на область загрузки или перетащите видео файл
   - Поддерживаемые форматы: MP4, AVI, MOV, MKV, FLV, WMV
   - Максимальный размер: 500 MB

2. **Анализ**
   - После загрузки анализ начинается автоматически
   - Вы можете видеть прогресс в реальном времени
   - Статус изменяется на "✓ OK" когда анализ завершен

3. **Результаты**
   - Нажмите на видео в списке чтобы увидеть детальные результаты
   - Система показывает:
     - Количество анализированных кадров
     - Длительность видео
     - Обнаруженное запрещённое содержимое
     - Временные метки обнаружений

4. **Удаление**
   - Используйте кнопку "Удалить" для удаления видео и результатов

## 🤖 Модели ИИ

### 1. YOLOv8 (Object Detection)
- **Назначение**: Обнаружение объектов (бутылки, люди, оружие и т.д.)
- **Размер модели**: ~250 MB
- **Скорость**: 30-50 FPS на CPU
- **Скачивание**: Автоматическое при первом запуске

### 2. NSFW Image Classifier (Transformers)
- **Назначение**: Классификация изображений на NSFW/SFW
- **Размер модели**: ~350 MB
- **Точность**: 95%+
- **Источник**: `Falconsai/nsfw_image_classification`
- **Скачивание**: Автоматическое при первом запуске

## ⚙️ Конфигурация

### Изменение параметров анализа

В файле `app.py` можно настроить:

```python
# Частота нарезки кадров (каждый N-ый кадр)
sample_rate = 5  # Увеличьте для большей скорости, уменьшьте для большей точности

# Порог уверенности YOLO
conf = 0.5  # 0.0-1.0, выше = строже

# Порог классификации NSFW
nsfw_threshold = 0.6  # 0.0-1.0
```

### Оптимизация производительности

**Для слабых ПК:**
```python
# В ContentAnalyzer.__init__():
self.yolo_model = YOLO('yolov8n.pt')  # используйте nano версию
sample_rate = 10  # Уменьшить количество кадров для анализа
```

**Для мощных ПК:**
```python
# Используйте более точные версии
self.yolo_model = YOLO('yolov8m.pt')  # medium версия
sample_rate = 2  # Анализировать каждый 2-ой кадр для большей точности
```

## 🔧 API Endpoints

### Загрузка видео
```
POST /api/upload
Content-Type: multipart/form-data

Ответ:
{
    "success": true,
    "video_id": "20240115_120530_video.mp4",
    "message": "Видео загружено, анализ начат"
}
```

### Получение прогресса
```
GET /api/progress/<video_id>

Ответ:
{
    "status": "analyzing",
    "progress": 45.5
}
```

### Получение результатов
```
GET /api/results/<video_id>

Ответ:
{
    "video_id": "...",
    "forbidden_content_found": true,
    "summary": {
        "total_frames": 150,
        "duration_seconds": 10.5,
        "forbidden_content": {
            "nudity": 5,
            "alcohol": 2,
            "tobacco": 0,
            "drugs": 0,
            "violence": 0,
            "weapon": 0
        }
    }
}
```

### Список видео
```
GET /api/videos

Ответ:
[
    {
        "video_id": "...",
        "timestamp": "2024-01-15T12:05:30",
        "forbidden_content_found": true,
        "frames_analyzed": 150
    }
]
```

### Удаление видео
```
DELETE /api/delete/<video_id>

Ответ:
{
    "success": true,
    "message": "Видео удалено"
}
```

### Проверка статуса
```
GET /api/health

Ответ:
{
    "status": "ok",
    "timestamp": "2024-01-15T12:05:30",
    "models_loaded": {
        "yolo": true,
        "classifier": true
    }
}
```

## 🐛 Устранение неполадок

### Проблема: "Модель не загружается"
**Решение:**
```bash
# Очистить кэш моделей
rm -rf ~/.cache/huggingface/
rm -rf ~/.cache/torch/

# Переустановить зависимости
pip install --upgrade transformers
```

### Проблема: "Ошибка CUDA"
**Решение:**
```bash
# Использовать CPU вместо GPU
export CUDA_VISIBLE_DEVICES=""
python app.py
```

### Проблема: "Низкая скорость анализа"
**Решение:**
- Используйте nano версию YOLOv8
- Увеличьте `sample_rate` (анализировать меньше кадров)
- Использование GPU значительно ускорит процесс

### Проблема: "Ошибка памяти (Out of Memory)"
**Решение:**
```python
# В app.py, уменьшите размер обработки:
resized = cv2.resize(frame, (320, 240))  # вместо (640, 480)
sample_rate = 10  # вместо 5
```

## 📊 Производительность

### На CPU (Intel i5, 8GB RAM):
- Видео 5 мин @ 30fps: ~2-3 минуты анализа
- Память: ~2-3 GB

### На GPU (RTX 2060):
- Видео 5 мин @ 30fps: ~20-30 секунд анализа
- Память: ~4-5 GB VRAM

## 🔐 Безопасность

- Все обработка происходит локально
- Видео не отправляются на удалённые серверы
- Используются только открытые модели
- Рекомендуется использовать HTTPS в production

## 📝 Лицензирование

### Используемые модели:
- **YOLOv8**: AGPLv3 / Enterprise License
- **NSFW Classifier**: MIT License
- **Transformers**: Apache 2.0

## 🚀 Расширение функционала

### Добавление новых классов для обнаружения

```python
# В ContentAnalyzer.analyze_video():
FORBIDDEN_CLASSES.update({
    'gambling': 'Азартные игры',
    'hate_speech': 'Ненавистническая речь',
    # ... и т.д.
})
```

### Интеграция с базой данных

```python
# Установка
pip install sqlalchemy

# Добавить в app.py:
from flask_sqlalchemy import SQLAlchemy
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///analyzer.db'
db = SQLAlchemy(app)
```

### Отправка уведомлений

```python
# Установка
pip install twilio

# Добавить в analyze_video_thread():
if results['forbidden_content_found']:
    send_notification(f"Найдено запрещённое содержимое в {video_id}")
```

## 📞 Поддержка

При возникновении проблем:

1. Проверьте версию Python: `python --version` (требуется 3.8+)
2. Проверьте установку зависимостей: `pip list`
3. Посмотрите логи: консоль при запуске приложения
4. Проверьте наличие свободного места на диске (минимум 5 GB)

## 📚 Дополнительные ресурсы

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [OpenCV Documentation](https://docs.opencv.org/)

## 🎓 Примеры использования

### Python Script

```python
from app import ContentAnalyzer

analyzer = ContentAnalyzer()
results = analyzer.analyze_video('video.mp4', 'video_id')

# Вывести результаты
print(f"Найдено запрещённого контента: {results['forbidden_content_found']}")
print(f"Наготы: {results['summary']['forbidden_content']['nudity']}")
```

### cURL (API)

```bash
# Загрузка видео
curl -X POST -F "file=@video.mp4" http://localhost:5000/api/upload

# Проверка прогресса
curl http://localhost:5000/api/progress/VIDEO_ID

# Получение результатов
curl http://localhost:5000/api/results/VIDEO_ID
```

## 📈 Будущие улучшения

- [ ] Поддержка потокового анализа (streaming)
- [ ] Интеграция с облачными хранилищами (S3, Google Drive)
- [ ] Экспорт отчётов (PDF, Excel)
- [ ] WebSocket для real-time обновлений
- [ ] Поддержка многоязычных интерфейсов
- [ ] Docker контейнеризация
- [ ] Возможность тонкой настройки моделей

## Пример анализа кадра
![Пример анализа кадра](image.png)


## 📄 Версия

**v1.0.0** - Начальный релиз (2024)





---

**Разработано для локального анализа видеоконтента** 🎬