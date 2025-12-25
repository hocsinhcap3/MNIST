"""
SIGN LANGUAGE RECOGNITION - COMPLETE SINGLE FILE
Nhận diện ký hiệu ngôn ngữ ký hiệu A-Z qua webcam
Tất cả trong một file - Không cần tách file model .h5 riêng
"""

import cv2
import numpy as np
import os
import sys
import time
from collections import deque

# ==================== TENSORFLOW/MEDIA PIPE IMPORT ====================
def setup_imports():
    """Xử lý import các thư viện với fallback"""
    
    # Thử import TensorFlow/Keras
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers, models
        TF_AVAILABLE = True
        print("TensorFlow/Keras đã sẵn sàng")
    except ImportError:
        print("TensorFlow chưa được cài đặt")
        print("   Chạy: pip install tensorflow")
        TF_AVAILABLE = False
        keras = None
        layers = None
        models = None
    
    # Thử import MediaPipe
    try:
        import mediapipe as mp
        # Kiểm tra phiên bản
        if hasattr(mp, 'solutions'):
            # Phiên bản cũ (Solutions API)
            MP_TYPE = 'solutions'
            mp_hands = mp.solutions.hands
            mp_drawing = mp.solutions.drawing_utils
            print(" MediaPipe Solutions API (phiên bản cũ)")
        else:
            # Phiên bản mới (Tasks API)
            MP_TYPE = 'tasks'
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
            print("MediaPipe Tasks API (phiên bản mới)")
        MP_AVAILABLE = True
    except ImportError:
        print("MediaPipe chưa được cài đặt")
        print("   Chạy: pip install mediapipe")
        MP_AVAILABLE = False
        MP_TYPE = None
        mp = None
    
    return TF_AVAILABLE, MP_AVAILABLE, MP_TYPE, keras, layers, models, mp

# ==================== SIGN MNIST DATASET ====================
class SignMNISTData:
    """Lớp tạo dữ liệu Sign MNIST giả lập để train model ngay trong code"""
    
    @staticmethod
    def create_synthetic_data(num_samples=1000):
        """Tạo dữ liệu giả lập cho training"""
        print("Đang tạo dữ liệu giả lập Sign MNIST...")
        
        # Tạo dữ liệu ngẫu nhiên (trong thực tế, bạn sẽ load từ CSV)
        X_train = np.random.randn(num_samples, 28, 28, 1).astype('float32') * 0.1 + 0.5
        y_train = np.random.randint(0, 26, num_samples)
        
        # Thêm một số pattern đơn giản cho từng chữ cái
        for i in range(num_samples):
            label = y_train[i]
            # Thêm pattern đơn giản dựa trên label
            if label < 13:  # A-M: pattern sáng ở giữa
                X_train[i, 10:18, 10:18, 0] = 0.8
            else:  # N-Z: pattern sáng ở viền
                X_train[i, 5:10, :, 0] = 0.7
                X_train[i, -10:-5, :, 0] = 0.7
        
        # Chuẩn hóa
        X_train = np.clip(X_train, 0, 1)
        
        # One-hot encoding
        y_train_onehot = np.zeros((num_samples, 26))
        y_train_onehot[np.arange(num_samples), y_train] = 1
        
        print(f"   Tạo xong {num_samples} mẫu training")
        return X_train, y_train, y_train_onehot
    
    @staticmethod
    def create_test_data(num_samples=200):
        """Tạo dữ liệu test giả lập"""
        X_test = np.random.randn(num_samples, 28, 28, 1).astype('float32') * 0.1 + 0.5
        y_test = np.random.randint(0, 26, num_samples)
        
        # One-hot encoding
        y_test_onehot = np.zeros((num_samples, 26))
        y_test_onehot[np.arange(num_samples), y_test] = 1
        
        print(f"   Tạo xong {num_samples} mẫu test")
        return X_test, y_test, y_test_onehot

# ==================== BUILD AND TRAIN MODEL ====================
def build_and_train_cnn_model(keras, layers, models):
    """Xây dựng và train model CNN ngay trong code"""
    
    print("\n" + "="*60)
    print("XÂY DỰNG VÀ TRAIN MODEL CNN")
    print("="*60)
    
    # 1. Tạo dữ liệu
    X_train, y_train, y_train_onehot = SignMNISTData.create_synthetic_data(5000)
    X_test, y_test, y_test_onehot = SignMNISTData.create_test_data(1000)
    
    # 2. Xây dựng model
    print(" Đang xây dựng model CNN...")
    
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        
        # Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),
        
        # Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # Block 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),
        
        # Dense layers
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Output layer
        layers.Dense(26, activation='softmax')
    ])
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0005),
        loss='categorical_crossentropy',
        metrics=['accuracy', 'top_k_categorical_accuracy']
    )
    
    model.summary()
    
    # 3. Train model
    print("Bắt đầu training...")
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
    ]
    
    # Training
    history = model.fit(
        X_train, y_train_onehot,
        epochs=30,
        batch_size=32,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1
    )
    
    # 4. Đánh giá
    print("\nĐánh giá model...")
    test_loss, test_acc, test_topk = model.evaluate(
        X_test, y_test_onehot, verbose=0
    )
    
    print(f"Test Accuracy: {test_acc:.2%}")
    print(f"Top-3 Accuracy: {test_topk:.2%}")
    
    # 5. Dự đoán thử
    print("\n🧪 Test dự đoán mẫu...")
    sample_indices = np.random.choice(len(X_test), 5, replace=False)
    for i, idx in enumerate(sample_indices):
        sample = X_test[idx:idx+1]
        true_label = y_test[idx]
        prediction = model.predict(sample, verbose=0)
        pred_label = np.argmax(prediction[0])
        confidence = prediction[0][pred_label]
        
        true_char = chr(65 + true_label) if true_label < 26 else '?'
        pred_char = chr(65 + pred_label) if pred_label < 26 else '?'
        
        print(f"   Mẫu {i+1}: Thực={true_char}, Dự đoán={pred_char} ({confidence:.1%})")
    
    return model

# ==================== HAND RECOGNITION SYSTEM ====================
class HandSignRecognizer:
    """Hệ thống nhận diện ký hiệu tay hoàn chỉnh"""
    
    def __init__(self, model, mp, mp_type):
        self.model = model
        self.mp = mp
        self.mp_type = mp_type
        
        # Labels A-Z
        self.labels = [chr(i) for i in range(65, 91)]
        
        # Cấu hình
        self.config = {
            'confidence_threshold': 0.65,
            'smoothing_window': 5,
            'hand_padding': 25,
            'show_landmarks': True,
            'show_fps': True
        }
        
        # Khởi tạo MediaPipe detector
        self.detector = self._init_mediapipe_detector()
        
        # Biến thống kê
        self.prediction_history = deque(maxlen=self.config['smoothing_window'])
        self.frame_count = 0
        self.detection_count = 0
        self.fps_buffer = deque(maxlen=30)
        self.start_time = time.time()
        
        # Màu sắc
        self.colors = {
            'bbox': (0, 255, 0),      # Xanh lá
            'text': (0, 0, 255),      # Đỏ
            'landmark': (255, 0, 0),  # Xanh dương
            'fps': (255, 255, 0),     # Vàng
            'stats': (255, 200, 0)    # Cam
        }
    
    def _init_mediapipe_detector(self):
        """Khởi tạo MediaPipe hand detector"""
        if self.mp_type == 'solutions':
            # Solutions API
            return self.mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.6
            )
        else:
            # Tasks API
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
            
            # Tạo detector với model mặc định
            base_options = mp_python.BaseOptions(
                model_asset_path=None  # Dùng model mặc định
            )
            options = mp_vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=1,
                min_hand_detection_confidence=0.6,
                min_tracking_confidence=0.6
            )
            return mp_vision.HandLandmarker.create_from_options(options)
    
    def preprocess_hand_image(self, hand_img):
        """Tiền xử lý ảnh tay"""
        if hand_img.size == 0:
            return None
        
        # 1. Grayscale
        gray = cv2.cvtColor(hand_img, cv2.COLOR_BGR2GRAY)
        
        # 2. Cân bằng histogram
        gray = cv2.equalizeHist(gray)
        
        # 3. Làm mờ
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # 4. Tăng cường độ tương phản
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        
        # 5. Resize
        resized = cv2.resize(gray, (28, 28))
        
        # 6. Đảo màu nếu cần
        if np.mean(resized) > 128:
            resized = 255 - resized
        
        # 7. Chuẩn hóa
        normalized = resized.astype('float32') / 255.0
        
        # 8. Reshape
        return normalized.reshape(1, 28, 28, 1)
    
    def get_hand_bounding_box(self, landmarks, frame_shape):
        """Lấy bounding box từ landmarks"""
        h, w = frame_shape[:2]
        
        # Lấy tọa độ
        if self.mp_type == 'solutions':
            x_coords = [lm.x for lm in landmarks.landmark]
            y_coords = [lm.y for lm in landmarks.landmark]
        else:
            x_coords = [lm.x for lm in landmarks]
            y_coords = [lm.y for lm in landmarks]
        
        # Tính bounding box
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        
        # Chuyển sang pixel và thêm padding
        padding = self.config['hand_padding']
        x1 = max(0, int(x_min * w) - padding)
        y1 = max(0, int(y_min * h) - padding)
        x2 = min(w, int(x_max * w) + padding)
        y2 = min(h, int(y_max * h) + padding)
        
        return x1, y1, x2, y2
    
    def draw_results(self, frame, bbox, label, confidence, landmarks=None):
        """Vẽ kết quả lên frame"""
        x1, y1, x2, y2 = bbox
        
        # Vẽ bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), 
                     self.colors['bbox'], 2)
        
        # Vẽ landmarks nếu có
        if landmarks and self.config['show_landmarks']:
            if self.mp_type == 'solutions':
                self.mp.solutions.drawing_utils.draw_landmarks(
                    frame, landmarks,
                    self.mp.solutions.hands.HAND_CONNECTIONS,
                    self.mp.solutions.drawing_utils.DrawingSpec(
                        color=self.colors['landmark'], thickness=2, circle_radius=3
                    ),
                    self.mp.solutions.drawing_utils.DrawingSpec(
                        color=(0, 255, 255), thickness=2
                    )
                )
            else:
                # Vẽ thủ công cho Tasks API
                h, w = frame.shape[:2]
                for lm in landmarks:
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    cv2.circle(frame, (x, y), 3, self.colors['landmark'], -1)
        
        # Vẽ nhãn với background
        text = f"{label} ({confidence:.0%})"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        
        # Background
        cv2.rectangle(frame, 
                     (x1, y1 - text_size[1] - 10),
                     (x1 + text_size[0] + 10, y1),
                     (0, 0, 0), -1)
        
        # Border cho background
        cv2.rectangle(frame, 
                     (x1, y1 - text_size[1] - 10),
                     (x1 + text_size[0] + 10, y1),
                     (255, 255, 255), 1)
        
        # Text
        cv2.putText(frame, text, (x1 + 5, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                   self.colors['text'], 2)
        
        return frame
    
    def smooth_prediction(self, label, confidence):
        """Làm mượt kết quả dự đoán"""
        # Thêm vào lịch sử
        self.prediction_history.append((label, confidence))
        
        # Cần ít nhất 3 mẫu
        if len(self.prediction_history) < 3:
            return None, 0
        
        # Đếm tần suất
        labels = [p[0] for p in self.prediction_history]
        confidences = [p[1] for p in self.prediction_history]
        
        # Tìm label phổ biến nhất
        from collections import Counter
        label_counts = Counter(labels)
        most_common = label_counts.most_common(1)[0][0]
        count = label_counts[most_common]
        
        # Cần xuất hiện trên 50%
        if count >= len(self.prediction_history) * 0.5:
            # Tính độ tin cậy trung bình
            relevant_confs = [c for l, c in zip(labels, confidences) 
                            if l == most_common]
            avg_conf = np.mean(relevant_confs)
            
            if avg_conf >= self.config['confidence_threshold']:
                return most_common, avg_conf
        
        return None, 0
    
    def run(self):
        """Chạy hệ thống nhận diện"""
        print("\n" + "="*60)
        print(" HỆ THỐNG NHẬN DIỆN KÝ HIỆU TAY")
        print("="*60)
        print("Hướng dẫn:")
        print("  • Đưa tay vào khung hình")
        print("  • Giữ tay ổn định 2-3 giây")
        print("  • Nhấn 'q' để thoát")
        print("  • Nhấn 'l' để bật/tắt landmarks")
        print("  • Nhấn '+'/'-' để điều chỉnh ngưỡng")
        print("  • Nhấn 's' để lưu ảnh")
        print("="*60)
        
        # Mở webcam
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print(" Không thể mở webcam!")
            return
        
        print(" Bắt đầu nhận diện...\n")
        
        try:
            while True:
                # Đọc frame
                ret, frame = cap.read()
                if not ret:
                    break
                
                self.frame_count += 1
                frame = cv2.flip(frame, 1)
                
                # Tính FPS
                current_time = time.time()
                fps = 1.0 / (current_time - self.start_time)
                self.start_time = current_time
                self.fps_buffer.append(fps)
                
                # Phát hiện tay
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                if self.mp_type == 'solutions':
                    # Solutions API
                    results = self.detector.process(rgb_frame)
                    if results.multi_hand_landmarks:
                        self.detection_count += 1
                        for landmarks in results.multi_hand_landmarks:
                            self._process_hand(frame, landmarks)
                else:
                    # Tasks API
                    mp_image = self.mp.Image(
                        image_format=self.mp.ImageFormat.SRGB,
                        data=rgb_frame
                    )
                    results = self.detector.detect(mp_image)
                    if results.hand_landmarks:
                        self.detection_count += 1
                        for landmarks in results.hand_landmarks:
                            self._process_hand(frame, landmarks)
                
                # Vẽ FPS
                if self.config['show_fps'] and self.fps_buffer:
                    avg_fps = np.mean(self.fps_buffer)
                    cv2.putText(frame, f"FPS: {avg_fps:.1f}", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                               self.colors['fps'], 2)
                
                # Vẽ thống kê
                stats = f"Detections: {self.detection_count}"
                cv2.putText(frame, stats, (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                           self.colors['stats'], 1)
                
                # Vẽ ngưỡng hiện tại
                threshold_text = f"Threshold: {self.config['confidence_threshold']:.0%}"
                cv2.putText(frame, threshold_text, (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                           self.colors['stats'], 1)
                
                # Hiển thị
                cv2.imshow("Sign Language Recognition", frame)
                
                # Xử lý phím
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\n Thoát chương trình...")
                    break
                elif key == ord('l'):
                    self.config['show_landmarks'] = not self.config['show_landmarks']
                    status = "BẬT" if self.config['show_landmarks'] else "TẮT"
                    print(f" Landmarks: {status}")
                elif key == ord('+'):
                    self.config['confidence_threshold'] = min(0.95, 
                        self.config['confidence_threshold'] + 0.05)
                    print(f" Ngưỡng: {self.config['confidence_threshold']:.0%}")
                elif key == ord('-'):
                    self.config['confidence_threshold'] = max(0.3, 
                        self.config['confidence_threshold'] - 0.05)
                    print(f"  Ngưỡng: {self.config['confidence_threshold']:.0%}")
                elif key == ord('s'):
                    filename = f"hand_capture_{int(time.time())}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f" Đã lưu: {filename}")
                elif key == ord('r'):
                    self.prediction_history.clear()
                    print(" Đã reset lịch sử dự đoán")
        
        except KeyboardInterrupt:
            print("\n  Dừng bởi người dùng")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("\n Đã đóng chương trình")
    
    def _process_hand(self, frame, landmarks):
        """Xử lý một bàn tay phát hiện được"""
        # Lấy bounding box
        bbox = self.get_hand_bounding_box(landmarks, frame.shape)
        x1, y1, x2, y2 = bbox
        
        # Crop ảnh tay
        hand_roi = frame[y1:y2, x1:x2]
        
        if hand_roi.size > 0 and hand_roi.shape[0] > 20 and hand_roi.shape[1] > 20:
            # Tiền xử lý
            processed = self.preprocess_hand_image(hand_roi)
            
            if processed is not None:
                # Dự đoán
                predictions = self.model.predict(processed, verbose=0)[0]
                pred_idx = np.argmax(predictions)
                confidence = predictions[pred_idx]
                
                if pred_idx < len(self.labels):
                    label = self.labels[pred_idx]
                    
                    # Làm mượt kết quả
                    final_label, final_conf = self.smooth_prediction(label, confidence)
                    
                    # Vẽ kết quả
                    if final_label:
                        frame = self.draw_results(frame, bbox, final_label, 
                                                final_conf, landmarks)
                        
                        # In ra console (mỗi 30 frame)
                        if self.frame_count % 30 == 0:
                            print(f"📱 {final_label} ({final_conf:.0%})")

# ==================== MAIN PROGRAM ====================
def main():
    """Chương trình chính"""
    print("="*70)
    print(" NHẬN DIỆN KÝ HIỆU NGÔN NGỮ KÝ HIỆU - ALL IN ONE")
    print("="*70)
    
    # 1. Kiểm tra và import thư viện
    TF_AVAILABLE, MP_AVAILABLE, MP_TYPE, keras, layers, models, mp = setup_imports()
    
    if not TF_AVAILABLE or not MP_AVAILABLE:
        print("\nCần cài đặt đầy đủ thư viện để chạy chương trình")
        print("   Chạy: pip install tensorflow mediapipe opencv-python numpy")
        sys.exit(1)
    
    # 2. Xây dựng và train model (hoặc load nếu có)
    model = None
    
    # Kiểm tra xem có file model .h5 không
    model_path = "../saved_model/sign_mnist_cnn.h5"
    if os.path.exists(model_path):
        print(f"\nPhát hiện model đã train: {model_path}")
        print("   Đang load model...")
        try:
            model = keras.models.load_model(model_path)
            print("   Đã load model từ file")
        except:
            print("   Lỗi load model, sẽ train model mới")
            model = build_and_train_cnn_model(keras, layers, models)
    else:
        print(f"\nKhông tìm thấy model tại: {model_path}")
        print("   Sẽ train model mới...")
        model = build_and_train_cnn_model(keras, layers, models)
    
    # 3. Khởi tạo và chạy hệ thống nhận diện
    recognizer = HandSignRecognizer(model, mp, MP_TYPE)
    recognizer.run()

# ==================== RUN PROGRAM ====================
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nLỖI: {e}")
        import traceback
        traceback.print_exc()
        input("\nNhấn Enter để thoát...") 
