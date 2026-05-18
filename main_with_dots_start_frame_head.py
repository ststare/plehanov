import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque

# --- НАСТРОЙКИ И ГИПЕРПАРАМЕТРЫ (НАУЧНЫЕ ПОРОГИ) ---
EAR_THRESHOLD = 0.21  # Порог закрытия глаз
MAR_THRESHOLD = 0.45  # Порог открытия рта для зевания
SMOOTH_ALPHA = 0.3  # Коэффициент фильтрации шумов тряски (EMA)

# Временные окна (в секундах)
MICROSLEEP_TIME = 2.0  # Глаза закрыты >= 1.5 сек -> Микросон
YAWN_DURATION_TIME = 2.0  # Рот открыт >= 2.0 сек -> Зевок
HEAD_DROP_TIME = 1.5  # Время плавного падения головы
PERCLOS_WINDOW = 20  # Окно анализа PERCLOS (в секундах)

# Индексы точек MediaPipe Face Mesh
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LIPS = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]

# 6 опорных точек для PnP (Нос, Подбородок, Левый/Правый глаз, Левый/Правый угол рта)
PnP_INDICES = [1, 152, 33, 263, 57, 287]

# Точки для оценки угла наклона головы (3D во внутреннем пространстве)
FACE_MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),  # Нос
    (0.0, -330.0, -65.0),  # Подбородок
    (-225.0, 170.0, -135.0),  # Левый глаз
    (225.0, 170.0, -135.0),  # Правый глаз
    (-150.0, -150.0, -125.0),  # Левый угол рта
    (150.0, -150.0, -125.0)  # Правый угол рта
], dtype=np.float32)


class DriverMonitorSystem:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

        # Переменные состояния (Защита от дребезга и тряски)
        self.smooth_ear = 0.3
        self.smooth_mar = 0.0
        self.smooth_pitch = 0.0

        # Новые переменные для отслеживания носа по Y
        self.nose_y_baseline = None  # Тут сохранится среднее "нормальное" положение носа
        self.nose_y_history = []  # Сюда собираем первые кадры для калибровки
        self.nose_low_start = None  # Таймер: как долго нос находится внизу

        # Таймеры событий
        self.eye_closed_start = None
        self.yawn_start = None
        self.head_drop_start = None

        # Исторические данные для сложных метрик
        self.perclos_history = deque(maxlen=int(PERCLOS_WINDOW * 30))  # Для 30 FPS
        self.base_pitch = None
        self.pitch_history = deque(maxlen=45)  # Окно в 1.5 секунды для тренда головы

        # Статистика сессии
        self.yawn_count = 0
        self.microsleep_count = 0
        self.status = "ACTIVE"
        self.alert_level = 0  # 0 - Норма, 1 - Внимание, 2 - КРИТИЧЕСКАЯ ТРЕВОГА

        # Флаг отображения сетки точек (Презентационный режим)
        self.show_landmarks = False

    @staticmethod
    def calculate_ear(landmarks, eye_indices, img_w, img_h):
        pts = [np.array([landmarks[i].x * img_w, landmarks[i].y * img_h]) for i in eye_indices]
        v1 = np.linalg.norm(pts[1] - pts[5])
        v2 = np.linalg.norm(pts[2] - pts[4])
        h = np.linalg.norm(pts[0] - pts[3])
        return (v1 + v2) / (2.0 * h)

    @staticmethod
    def calculate_mar(landmarks, lip_indices, img_w, img_h):
        # Берём строго фиксированные точки MediaPipe Face Mesh напрямую
        # 13 и 14 — внутренний контур губ (вертикаль)
        p13 = np.array([landmarks[13].x * img_w, landmarks[13].y * img_h])
        p14 = np.array([landmarks[14].x * img_w, landmarks[14].y * img_h])

        # 78 и 308 — крайние уголки губ (горизонталь)
        p78 = np.array([landmarks[78].x * img_w, landmarks[78].y * img_h])
        p308 = np.array([landmarks[308].x * img_w, landmarks[308].y * img_h])

        # Считаем чистые евклидовы расстояния
        v = np.linalg.norm(p13 - p14)
        h = np.linalg.norm(p78 - p308)

        return v / h

    def get_head_pose(self, landmarks, img_w, img_h):
        image_points = np.array([
            (landmarks[1].x * img_w, landmarks[1].y * img_h),  # Нос
            (landmarks[152].x * img_w, landmarks[152].y * img_h),  # Подбородок
            (landmarks[33].x * img_w, landmarks[33].y * img_h),  # Левый глаз
            (landmarks[263].x * img_w, landmarks[263].y * img_h),  # Правый глаз
            (landmarks[57].x * img_w, landmarks[57].y * img_h),  # Левый угол рта
            (landmarks[287].x * img_w, landmarks[287].y * img_h)  # Правый угол рта
        ], dtype=np.float32)

        focal_length = img_w
        center = (img_w / 2, img_h / 2)
        camera_matrix = np.array([[focal_length, 0, center[0]], [0, focal_length, center[1]], [0, 0, 1]],
                                 dtype=np.float32)
        dist_coeffs = np.zeros((4, 1))

        success, rotation_vector, translation_vector = cv2.solvePnP(
            FACE_MODEL_POINTS, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )

        if success:
            rmat, _ = cv2.Rodrigues(rotation_vector)
            pitch = np.arcsin(-rmat[2, 0])
            pitch_degrees = np.degrees(pitch)
            return pitch_degrees
        return 0.0

    def process_frame(self, frame):
        h, w, _ = frame.shape
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        equ = cv2.equalizeHist(gray)
        frame_prep = cv2.merge([equ, equ, equ])

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        current_time = time.time()

        # Задаем базовые значения (они перезапишутся, если лицо в кадре)
        current_alert = 0
        current_status = "LOOKING AHEAD"

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark

            # 1. Сбор базовых метрик
            ear_l = self.calculate_ear(landmarks, LEFT_EYE, w, h)
            ear_r = self.calculate_ear(landmarks, RIGHT_EYE, w, h)
            raw_ear = (ear_l + ear_r) / 2.0
            raw_mar = self.calculate_mar(landmarks, LIPS, w, h)

            # Получаем текущую координату Y для кончика носа (индекс 1 в MediaPipe)
            current_nose_y = landmarks[1].y * h

            # --- АВТОКАЛИБРОВКА НОСА (Первые 90 кадров / ~3 секунды) ---
            if self.nose_y_baseline is None:
                current_status = "CALIBRATING HEAD POSITION..."
                self.nose_y_history.append(current_nose_y)
                if len(self.nose_y_history) >= 90:
                    self.nose_y_baseline = sum(self.nose_y_history) / len(self.nose_y_history)
                    print(f"Калибровка завершена! Базовый Y носа: {self.nose_y_baseline:.2f}")
            # -----------------------------------------------------------

            # 2. Экспоненциальное сглаживание шумов
            self.smooth_ear = (SMOOTH_ALPHA * raw_ear) + ((1 - SMOOTH_ALPHA) * self.smooth_ear)
            self.smooth_mar = (SMOOTH_ALPHA * raw_mar) + ((1 - SMOOTH_ALPHA) * self.smooth_mar)
            # Добавляем плавность для Y носа:
            self.smooth_pitch = (SMOOTH_ALPHA * current_nose_y) + ((1 - SMOOTH_ALPHA) * self.smooth_pitch)

            # --- ЛОГИКА АНАЛИЗА НАУЧНЫХ МЕТРИК ---
            is_closed = 1 if self.smooth_ear < EAR_THRESHOLD else 0
            self.perclos_history.append(is_closed)
            perclos_val = (sum(self.perclos_history) / len(self.perclos_history)) * 100

            # А. Зевание (Приоритет 1 - WARNING)
            if self.smooth_mar > MAR_THRESHOLD:
                if self.yawn_start is None:
                    self.yawn_start = current_time
                elif current_time - self.yawn_start >= YAWN_DURATION_TIME:
                    current_alert = max(current_alert, 1)
                    current_status = "WARNING: YAWNING DETECTED"
            else:
                if self.yawn_start and (current_time - self.yawn_start >= YAWN_DURATION_TIME):
                    self.yawn_count += 1
                self.yawn_start = None

            # Б. Накопленная усталость PERCLOS (Приоритет 1 - WARNING)
            if perclos_val > 15.0:
                current_alert = max(current_alert, 1)
                current_status = "WARNING: HIGH ACCUMULATED FATIGUE"

            # В. Микросон (Приоритет 2 - CRITICAL)
            if self.smooth_ear < EAR_THRESHOLD:
                if self.eye_closed_start is None:
                    self.eye_closed_start = current_time
                elif current_time - self.eye_closed_start >= MICROSLEEP_TIME:
                    current_alert = max(current_alert, 2)
                    current_status = "CRITICAL: MICROSLEEP DETECTED"
                else:
                    current_alert = max(current_alert, 1)
                    current_status = "WARNING: EYES CLOSED"
            else:
                if self.eye_closed_start and (current_time - self.eye_closed_start >= MICROSLEEP_TIME):
                    self.microsleep_count += 1
                self.eye_closed_start = None

            # Г. Опускание головы по оси Y (Приоритет 2 - CRITICAL)
            if self.nose_y_baseline is not None:
                if current_nose_y > (self.nose_y_baseline + 45):
                    if self.nose_low_start is None:
                        self.nose_low_start = current_time
                    elif current_time - self.nose_low_start >= HEAD_DROP_TIME:
                        current_alert = max(current_alert, 2)
                        current_status = "CRITICAL: HEAD DROPPED (WAKE UP)"
                else:
                    self.nose_low_start = None

            # Записываем финальные проверенные значения в переменные класса
            self.alert_level = current_alert
            self.status = current_status

            # Отрисовка интерактивной сетки ключевых точек
            if self.show_landmarks:
                frame = self.draw_mesh_points(frame, landmarks, w, h)

            # Отрисовка интерфейса (Презентационный HUD)
            frame = self.draw_hud(frame, w, h, perclos_val)
        else:
            self.status = "DRIVER DISTRACTED / NOT FOUND"
            self.alert_level = 1
            frame = self.draw_hud(frame, w, h, 0.0)

        return frame

    def draw_mesh_points(self, frame, landmarks, w, h):
        """ Отрисовка точек с цветовым кодированием для демонстрации структуры алгоритма """
        for idx, lm in enumerate(landmarks):
            cx, cy = int(lm.x * w), int(lm.y * h)

            # 1. Приоритет 3D-ориентации головы (6 опорных точек PnP) -> Ярко-красный
            if idx in PnP_INDICES:
                cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
                cv2.circle(frame, (cx, cy), 6, (255, 255, 255), 1)  # Белый контур для акцента
            # 2. Индексы глаз (EAR / PERCLOS) -> Зеленый
            elif idx in LEFT_EYE or idx in RIGHT_EYE:
                cv2.circle(frame, (cx, cy), 2, (0, 255, 0), -1)
            # 3. Индексы рта (MAR / Зевание) -> Синий
            elif idx in LIPS:
                cv2.circle(frame, (cx, cy), 2, (255, 100, 0), -1)
            # 4. Все остальные фоновые точки меша лица -> Серый полупрозрачный
            else:
                cv2.circle(frame, (cx, cy), 1, (180, 180, 180), -1)
        return frame

    def draw_hud(self, frame, w, h, perclos_val):
        overlay = frame.copy()

        if self.alert_level == 2:
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), 6)
            if int(time.time() * 5) % 2 == 0:
                cv2.rectangle(overlay, (0, h // 2 - 60), (w, h // 2 + 60), (0, 0, 255), -1)
                cv2.putText(overlay, "!!! WAKE UP !!!", (w // 2 - 250, h // 2 + 20),
                            cv2.FONT_HERSHEY_DUPLEX, 2.0, (255, 255, 255), 5, cv2.LINE_AA)

        cv2.rectangle(overlay, (w - 380, 0), (w, h), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        color_white = (255, 255, 255)
        cv2.putText(frame, "DMS ENTERPRISE v1.0", (w - 360, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 242, 255), 2)
        cv2.line(frame, (w - 360, 55), (w - 20, 55), (100, 100, 100), 1)

        cv2.putText(frame, f"EAR (Eyes): {self.smooth_ear:.2f}", (w - 360, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    color_white, 1)
        cv2.rectangle(frame, (w - 150, 85), (w - 20, 100), (50, 50, 50), -1)
        ear_w = int(max(0, min(1, self.smooth_ear / 0.4)) * 130)
        cv2.rectangle(frame, (w - 150, 85), (w - 150 + ear_w, 100),
                      (0, 255, 0) if self.smooth_ear > EAR_THRESHOLD else (0, 0, 255), -1)

        cv2.putText(frame, f"MAR (Mouth): {self.smooth_mar:.2f}", (w - 360, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    color_white, 1)
        # Вместо старого Head Pitch выводим текущую позицию Y носа
        if self.nose_y_baseline is not None:
            nose_display = self.smooth_pitch - self.nose_y_baseline
            cv2.putText(frame, f"Head Pitch: {nose_display:+.1f} ", (w - 360, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        color_white, 1)
        else:
            cv2.putText(frame, "Head Pitch: Calibrating...", (w - 360, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        color_white, 1)

        cv2.line(frame, (w - 360, 210), (w - 20, 210), (100, 100, 100), 1)
        cv2.putText(frame, f"PERCLOS (20s): {perclos_val:.1f}%", (w - 360, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 200, 0), 2)
        cv2.putText(frame, f"Microsleeps: {self.microsleep_count}", (w - 360, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    color_white, 1)
        cv2.putText(frame, f"Yawns: {self.yawn_count}", (w - 360, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_white, 1)

        # Инструкция по переключению режимов в презентационной панели
        cv2.line(frame, (w - 360, 350), (w - 20, 350), (60, 60, 60), 1)
        mesh_status = "ON" if self.show_landmarks else "OFF"
        cv2.putText(frame, f"Press 'D' to toggle Mesh: {mesh_status}", (w - 360, 375), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 242, 255), 1)

        cv2.line(frame, (w - 360, 395), (w - 20, 395), (100, 100, 100), 1)
        status_color = (0, 255, 0) if self.alert_level == 0 else (
            (0, 165, 255) if self.alert_level == 1 else (0, 0, 255))
        cv2.putText(frame, "SYSTEM STATUS:", (w - 360, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        cv2.putText(frame, self.status, (w - 360, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

        return frame

if __name__ == "__main__":
    video_path = 'stella.mp4'

    dms = DriverMonitorSystem()
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Ошибка: Не удалось открыть видеофайл {video_path}. Проверьте путь.")
        exit()

    start_frame = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    print(f"DMS Система запущена с {start_frame}-го кадра.")
    print(" -> Нажмите 'd' на клавиатуре для включения/выключения сетки точек.")
    print(" -> Нажмите 'q' для выхода из режима демонстрации.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            continue

        frame = cv2.resize(frame, (1020, 640))
        processed_frame = dms.process_frame(frame)
        cv2.imshow("Automotive DMS - Scientific Validation HUD", processed_frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('d') or key == ord('D') or key == 130 or key == 162:
            dms.show_landmarks = not dms.show_landmarks

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()