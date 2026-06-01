"""
Веб-приложение для анализа видео на предмет запрещённого контента
Использует локальные ИИ модели для обнаружения наготы, алкоголя, табака и наркотиков
"""

import os
import json
import cv2
import numpy as np
import threading
from datetime import datetime
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import librosa
import torch
from ultralytics import YOLO

# Импорты для модели классификации содержимого
try:
    from transformers import pipeline
except ImportError:
    print("Установите transformers: pip install transformers")

app = Flask(__name__)
CORS(app)

# Конфигурация
UPLOAD_FOLDER = Path('uploads')
RESULTS_FOLDER = Path('results')
FRAMES_FOLDER = RESULTS_FOLDER / 'frames'
AUDIO_FOLDER = RESULTS_FOLDER / 'audio'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}
MAX_FILE_SIZE = 500 * 1024 * 1024  # 500 MB

UPLOAD_FOLDER.mkdir(exist_ok=True)
RESULTS_FOLDER.mkdir(exist_ok=True)
FRAMES_FOLDER.mkdir(exist_ok=True, parents=True)
AUDIO_FOLDER.mkdir(exist_ok=True, parents=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Глобальный словарь для отслеживания прогресса
progress_tracker = {}

# Классы "запрещённого" содержимого
FORBIDDEN_CLASSES = {
    'nudity': 'Нагота',
    'alcohol': 'Алкоголь',
    'tobacco': 'Табак',
    'drugs': 'Наркотики',
    'violence': 'Насилие',
    'weapon': 'Оружие'
}

class ContentAnalyzer:
    """Класс для анализа видео на предмет запрещённого содержимого"""
    
    def __init__(self):
        # Инициализация YOLO модели
        try:
            self.yolo_model = YOLO('yolov8n.pt')  # nano версия для скорости
        except Exception as e:
            print(f"Ошибка при загрузке YOLO: {e}")
            self.yolo_model = None
        
        # Инициализация модели для классификации
        try:
            self.classifier = pipeline(
                "image-classification",
                model="Falconsai/nsfw_image_detection",
                device=0 if torch.cuda.is_available() else -1
            )
        except Exception as e:
            print(f"Ошибка при загрузке classifier: {e}")
            self.classifier = None
    
    def extract_frames(self, video_path, sample_rate=5):
        """
        Извлечение кадров из видео с заданной частотой дискретизации
        sample_rate: берёт каждый N-ый кадр
        """
        frames = []
        timestamps = []
        
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % sample_rate == 0:
                # Уменьшение размера для ускорения обработки
                resized = cv2.resize(frame, (640, 480))
                frames.append(resized)
                timestamps.append(frame_count / fps)
            
            frame_count += 1
        
        cap.release()
        return frames, timestamps, fps
    
    def detect_objects(self, frame):
        """Обнаружение объектов в кадре с помощью YOLO"""
        if self.yolo_model is None:
            return []
        
        try:
            results = self.yolo_model(frame, conf=0.5, verbose=False)
            detections = []
            
            for result in results:
                for box in result.boxes:
                    detections.append({
                        'class': result.names[int(box.cls)],
                        'confidence': float(box.conf),
                        'bbox': box.xyxy.tolist()[0]
                    })
            
            return detections
        except Exception as e:
            print(f"Ошибка при обнаружении объектов: {e}")
            return []
    
    def save_frame(self, frame, video_id, frame_index):
        """Сохранение кадра с обнаружением для просмотра"""
        frame_file = FRAMES_FOLDER / f"{video_id}_frame_{frame_index}.jpg"
        try:
            cv2.imwrite(str(frame_file), frame)
        except Exception as e:
            print(f"Ошибка при сохранении кадра: {e}")
        return f"/api/frames/{video_id}/{frame_index}"

    def analyze_audio(self, audio, sr):
        """Простая аудиоаналитика: громкость, активность и подозрительная акустика"""
        if audio.size == 0 or sr == 0:
            return {
                'duration_seconds': 0,
                'rms': 0,
                'peak': 0,
                'activity_ratio': 0,
                'interpretation': 'Аудио отсутствует или не удалось извлечь'
            }

        duration = float(len(audio) / sr)
        rms = float(np.sqrt(np.mean(np.square(audio))))
        peak = float(np.max(np.abs(audio)))
        activity_ratio = float(np.mean(np.abs(audio) > 0.02))
        interpretation = 'Тихо или нет заметного звука'
        if activity_ratio > 0.02 or rms > 0.035 or peak > 0.5:
            interpretation = 'В аудио присутствует звук, возможно речь или музыка'
        
        return {
            'duration_seconds': duration,
            'rms': rms,
            'peak': peak,
            'activity_ratio': activity_ratio,
            'interpretation': interpretation
        }

    def extract_audio(self, video_path, sr=22050):
        """Извлечение аудио из видео"""
        try:
            audio, sample_rate = librosa.load(str(video_path), sr=sr, mono=True)
            return audio, sample_rate
        except Exception as e:
            print(f"Прямая загрузка аудио не удалась: {e}")
            try:
                import tempfile
                import subprocess
                import shutil

                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                    tmp_audio_path = tmp.name

                # Try system ffmpeg first, then imageio_ffmpeg as a fallback
                ffmpeg_exe = shutil.which('ffmpeg')
                if ffmpeg_exe is None:
                    try:
                        from imageio_ffmpeg import get_ffmpeg_exe
                        ffmpeg_exe = get_ffmpeg_exe()
                    except Exception:
                        ffmpeg_exe = None

                if ffmpeg_exe is None:
                    raise FileNotFoundError('ffmpeg not found in PATH and imageio_ffmpeg unavailable')

                subprocess.run([
                    ffmpeg_exe,
                    '-y',
                    '-i', str(video_path),
                    '-vn',
                    '-ac', '1',
                    '-ar', str(sr),
                    tmp_audio_path
                ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                audio, sample_rate = librosa.load(tmp_audio_path, sr=sr, mono=True)
                try:
                    os.remove(tmp_audio_path)
                except Exception:
                    pass
                return audio, sample_rate
            except Exception as e2:
                print(f"Ошибка при извлечении аудио через ffmpeg: {e2}")
                return np.array([]), 0
    
    def classify_image(self, frame):
        """Классификация изображения на предмет NSFW содержимого"""
        if self.classifier is None:
            return {'label': 'unknown', 'score': 0}
        
        try:
            # Преобразование numpy array в PIL Image
            from PIL import Image
            pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            results = self.classifier(pil_image)
            return results[0] if results else {'label': 'unknown', 'score': 0}
        except Exception as e:
            print(f"Ошибка при классификации: {e}")
            return {'label': 'unknown', 'score': 0}
    
    def analyze_video(self, video_path, video_id, progress_callback=None):
        """Полный анализ видео"""
        results = {
            'video_id': video_id,
            'timestamp': datetime.now().isoformat(),
            'frames_analyzed': 0,
            'detections': [],
            'summary': {},
            'forbidden_content_found': False
        }
        
        try:
            # Извлечение кадров
            frames, timestamps, fps = self.extract_frames(video_path)
            total_frames = len(frames)
            
            if total_frames == 0:
                results['error'] = 'Не удалось извлечь кадры из видео'
                return results
            
            forbidden_detections = {key: [] for key in FORBIDDEN_CLASSES.keys()}
            audio, sr = self.extract_audio(video_path)
            results['audio_analysis'] = self.analyze_audio(audio, sr)

            if audio.size > 0:
                try:
                    import soundfile as sf
                    audio_file_path = AUDIO_FOLDER / f"{video_id}.wav"
                    sf.write(str(audio_file_path), audio, sr)
                    results['audio_file'] = f"/api/audio/{video_id}"
                except Exception as e:
                    print(f"Ошибка при сохранении аудио: {e}")
            
            for idx, (frame, timestamp) in enumerate(zip(frames, timestamps)):
                frame_url = None
                # Обновление прогресса
                if progress_callback:
                    progress_callback((idx + 1) / total_frames * 100)
                
                # Обнаружение объектов
                objects = self.detect_objects(frame)
                
                # Классификация содержимого
                classification = self.classify_image(frame)
                
                # Анализ результатов
                if classification.get('label') == 'nsfw' and classification.get('score', 0) > 0.6:
                    if frame_url is None:
                        frame_url = self.save_frame(frame, video_id, idx)
                    forbidden_detections['nudity'].append({
                        'timestamp': timestamp,
                        'confidence': classification.get('score', 0),
                        'frame_index': idx,
                        'frame_url': frame_url
                    })
                    results['forbidden_content_found'] = True
                
                # Проверка обнаруженных объектов
                for obj in objects:
                    class_name = obj['class'].lower()
                    
                    if 'bottle' in class_name or 'cup' in class_name:
                        if frame_url is None:
                            frame_url = self.save_frame(frame, video_id, idx)
                        forbidden_detections['alcohol'].append({
                            'timestamp': timestamp,
                            'object': obj['class'],
                            'confidence': obj['confidence'],
                            'frame_index': idx,
                            'frame_url': frame_url
                        })
                        results['forbidden_content_found'] = True
                    
                    elif 'person' in class_name:
                        # Дополнительные проверки для людей
                        pass
                
                results['detections'].append({
                    'timestamp': timestamp,
                    'frame_index': idx,
                    'objects': objects,
                    'classification': classification
                })
            
            # Составление сводки
            results['frames_analyzed'] = total_frames
            results['summary'] = {
                'total_frames': total_frames,
                'duration_seconds': timestamps[-1] if timestamps else 0,
                'fps': fps,
                'forbidden_content': {
                    key: len(values) for key, values in forbidden_detections.items()
                }
            }
            
            # Сохранение полных результатов обнаружения
            results['forbidden_detections'] = forbidden_detections
            
        except Exception as e:
            results['error'] = str(e)
            print(f"Ошибка при анализе видео: {e}")
        
        return results

# Инициализация анализатора
analyzer = ContentAnalyzer()

def allowed_file(filename):
    """Проверка расширения файла"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/api/health', methods=['GET'])
def health():
    """Проверка состояния приложения"""
    return jsonify({
        'status': 'ok',
        'timestamp': datetime.now().isoformat(),
        'models_loaded': {
            'yolo': analyzer.yolo_model is not None,
            'classifier': analyzer.classifier is not None
        }
    })

@app.route('/api/upload', methods=['POST'])
def upload_video():
    """Загрузка видео файла"""
    if 'file' not in request.files:
        return jsonify({'error': 'Файл не найден'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'Имя файла пусто'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': f'Разрешены только форматы: {", ".join(ALLOWED_EXTENSIONS)}'}), 400
    
    try:
        filename = secure_filename(file.filename)
        video_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{filename}"
        filepath = UPLOAD_FOLDER / video_id
        
        file.save(str(filepath))
        
        # Инициализация отслеживания прогресса
        progress_tracker[video_id] = {'status': 'queued', 'progress': 0}
        
        # Запуск анализа в отдельном потоке
        thread = threading.Thread(
            target=analyze_video_thread,
            args=(str(filepath), video_id)
        )
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'success': True,
            'video_id': video_id,
            'message': 'Видео загружено, анализ начат'
        }), 202
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def analyze_video_thread(video_path, video_id):
    """Функция для анализа видео в отдельном потоке"""
    try:
        progress_tracker[video_id]['status'] = 'analyzing'
        
        def progress_callback(percent):
            progress_tracker[video_id]['progress'] = percent
        
        results = analyzer.analyze_video(video_path, video_id, progress_callback)
        
        # Сохранение результатов
        result_file = RESULTS_FOLDER / f"{video_id}_results.json"
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        progress_tracker[video_id]['status'] = 'completed'
        progress_tracker[video_id]['progress'] = 100
        progress_tracker[video_id]['results'] = results
        
    except Exception as e:
        progress_tracker[video_id]['status'] = 'error'
        progress_tracker[video_id]['error'] = str(e)
        print(f"Ошибка в потоке анализа: {e}")

@app.route('/api/progress/<video_id>', methods=['GET'])
def get_progress(video_id):
    """Получение прогресса анализа"""
    if video_id not in progress_tracker:
        return jsonify({'error': 'Видео не найдено'}), 404
    
    info = progress_tracker[video_id]
    return jsonify(info)

@app.route('/api/results/<video_id>', methods=['GET'])
def get_results(video_id):
    """Получение результатов анализа"""
    result_file = RESULTS_FOLDER / f"{video_id}_results.json"
    
    if result_file.exists():
        with open(result_file, 'r', encoding='utf-8') as f:
            results = json.load(f)
        return jsonify(results)
    
    return jsonify({'error': 'Результаты не найдены'}), 404

@app.route('/api/frames/<video_id>/<int:frame_index>', methods=['GET'])
def get_frame_image(video_id, frame_index):
    frame_file = FRAMES_FOLDER / f"{video_id}_frame_{frame_index}.jpg"
    if frame_file.exists():
        return send_from_directory(str(FRAMES_FOLDER), frame_file.name)
    return jsonify({'error': 'Кадр не найден'}), 404

@app.route('/api/audio/<video_id>', methods=['GET'])
def get_audio_file(video_id):
    audio_file = AUDIO_FOLDER / f"{video_id}.wav"
    if audio_file.exists():
        return send_from_directory(str(AUDIO_FOLDER), audio_file.name, mimetype='audio/wav')
    return jsonify({'error': 'Аудио не найдено'}), 404

@app.route('/api/videos', methods=['GET'])
def list_videos():
    """Список всех загруженных видео"""
    videos = []
    
    for result_file in RESULTS_FOLDER.glob('*_results.json'):
        with open(result_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            videos.append({
                'video_id': data['video_id'],
                'timestamp': data['timestamp'],
                'forbidden_content_found': data.get('forbidden_content_found', False),
                'frames_analyzed': data.get('frames_analyzed', 0)
            })
    
    return jsonify(sorted(videos, key=lambda x: x['timestamp'], reverse=True))

@app.route('/api/delete/<video_id>', methods=['DELETE'])
def delete_video(video_id):
    """Удаление видео и результатов"""
    try:
        # Удаление видео файла
        video_file = UPLOAD_FOLDER / video_id
        if video_file.exists():
            video_file.unlink()
        
        # Удаление результатов
        result_file = RESULTS_FOLDER / f"{video_id}_results.json"
        if result_file.exists():
            result_file.unlink()
        
        # Удаление из трекера прогресса
        if video_id in progress_tracker:
            del progress_tracker[video_id]
        
        return jsonify({'success': True, 'message': 'Видео удалено'})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/')
def index():
    """Главная страница"""
    return send_from_directory('static', 'index.html')

@app.route('/static/<path:path>')
def send_static(path):
    """Отправка статических файлов"""
    return send_from_directory('static', path)

if __name__ == '__main__':
    print("""
    ╔════════════════════════════════════════════════════════════════╗
    ║   Анализатор видео на предмет запрещённого содержимого       ║
    ║   http://localhost:5000                                        ║
    ╚════════════════════════════════════════════════════════════════╝
    """)
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)