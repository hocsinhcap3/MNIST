"""
Nhận diện ký hiệu ngôn ngữ ký hiệu qua Webcam
Tích hợp MediaPipe Hands (Tasks API) và CNN model
Author: Your Name
"""

import cv2
import numpy as np
import os
import sys
from pathlib import Path
from tensorflow.keras.models import load_model

# ==================== 1. IMPORT MEDIAPIPE TASKS API ====================
try:
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    import mediapipe as mp
    MP_AVAILABLE = True
except ImportError as e:
    print(f"Lỗi import MediaPipe: {e}")
    print("Vui lòng cài đặt: pip install mediapipe")
    sys.exit(1)

# ==================== 2. CẤU HÌNH ĐƯỜNG DẪN ====================
# Lấy đường dẫn thư mục hiện tại
SCRIPT_DIR = Path(__file__).parent.absolute()

# Đường dẫn đến model CNN (đã train)
CNN_MODEL_PATH = SCRIPT_DIR / ".." / "saved_model" / "sign_mnist_cnn.h5"

# Đường dẫn đến model MediaPipe (sẽ tự động tải)
MP_MODEL_PATH = SCRIPT_DIR / "hand_landmarker.task"

# Label A-Z (0-25)
LABELS = [chr(i) for i in range(65, 91)]  # ['A', 'B', ..., 'Z']

# ==================== 3. KIỂM TRA VÀ TẢI MODELS ====================
def setup_models():
    """Kiểm tra và tải các model cần thiết"""
    
    # Kiểm tra model CNN
    if not CNN_MODEL_PATH.exists():
        print(f"❌ Không tìm thấy model CNN: {CNN_MODEL_PATH}")
        print("   Vui lòng train model trước (chạy train.py)")
        sys.exit(1)
    
    # Tải model CNN
    print("📦 Đang tải model CNN...")
    try:
        cnn_model = load_model(str(CNN_MODEL_PATH))
        print(f"   ✓ Model CNN đã tải: {CNN_MODEL_PATH.name}")
    except Exception as e:
        print(f"❌ Lỗi tải model CNN: {e}")
        sys.exit(1)
    
    # Kiểm tra model MediaPipe
    if not MP_MODEL_PATH.exists():
        print(f"⚠  Không tìm thấy model MediaPipe, đang tải...")
        download_mediapipe_model()
    
    return cnn_model

def download_mediapipe_model():
    """Tải model MediaPipe từ internet"""
    import urllib.request
    
    model_url = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )
    
    try:
        print(f"   Đang tải từ: {model_url}")
        urllib.request.urlretrieve(model_url, str(MP_MODEL_PATH))
        print(f"   ✓ Đã tải model MediaPipe: {MP_MODEL_PATH.name}")
    except Exception as e:
        print(f"❌ Lỗi tải model MediaPipe: {e}")
        print("   Vui lòng tải thủ công và đặt trong thư mục src/")
        sys.exit(1)

# ==================== 4. KHỞI TẠO MEDIAPIPE HAND DETECTOR ====================
def create_hand_detector():
    """Tạo và cấu hình MediaPipe Hand Landmarker"""
    
    base_options = python.BaseOptions(
        model_asset_path=str(MP_MODEL_PATH)
    )
    
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,                    # Số tay tối đa phát hiện
        min_hand_detection_confidence=0.5,  # Ngưỡng phát hiện
        min_hand_presence_confidence=0.5,   # Ngưỡng hiện diện tay
        min_tracking_confidence=0.5,        # Ngưỡng theo dõi
        running_mode=vision.RunningMode.VIDEO  # Chế độ video
    )
    
    detector = vision.HandLandmarker.create_from_options(options)
    print("   ✓ MediaPipe Hand Detector đã sẵn sàng")
    return detector

# ==================== 5. TIỀN XỬ LÝ ẢNH TAY ====================
def preprocess_hand_image(hand_roi):
    """
    Tiền xử lý ảnh tay cho model CNN
    Input: ROI từ webcam (BGR)
    Output: Ảnh đã chuẩn hóa (1, 28, 28, 1)
    """
    if hand_roi.size == 0:
        return None
    
    # Chuyển sang grayscale
    gray = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2GRAY)
    
    # Resize về 28x28
    resized = cv2.resize(gray, (28, 28))
    
    # Chuẩn hóa về [0, 1]
    normalized = resized.astype('float32') / 255.0
    
    # Reshape cho model CNN (batch, height, width, channels)
    reshaped = normalized.reshape(1, 28, 28, 1)
    
    return reshaped

# ==================== 6. LẤY BOUNDING BOX TỪ LANDMARKS ====================
def get_hand_bounding_box(hand_landmarks, image_shape, padding=20):
    """
    Tính bounding box từ landmarks
    Returns: (x1, y1, x2, y2)
    """
    h, w = image_shape[:2]
    
    # Lấy tọa độ X, Y từ landmarks
    x_coords = [landmark.x for landmark in hand_landmarks]
    y_coords = [landmark.y for landmark in hand_landmarks]
    
    # Chuyển từ tọa độ chuẩn hóa (0-1) sang pixel
    x_min = int(min(x_coords) * w)
    y_min = int(min(y_coords) * h)
    x_max = int(max(x_coords) * w)
    y_max = int(max(y_coords) * h)
    
    # Thêm padding
    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)
    x_max = min(w, x_max + padding)
    y_max = min(h, y_max + padding)
    
    return x_min, y_min, x_max, y_max

# ==================== 7. VẼ KẾT QUẢ LÊN FRAME ====================
def draw_results(frame, bbox, label, confidence, landmarks=None):
    """
    Vẽ bounding box, label và landmarks lên frame
    """
    x1, y1, x2, y2 = bbox
    
    # Vẽ bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # Vẽ label với độ tin cậy
    label_text = f"{label}: {confidence:.1%}"
    cv2.putText(frame, label_text, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    # Vẽ landmarks (tùy chọn)
    if landmarks:
        h, w = frame.shape[:2]
        for landmark in landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            cv2.circle(frame, (x, y), 3, (255, 0, 0), -1)
    
    # Vẽ FPS (nếu có)
    if hasattr(draw_results, 'fps'):
        fps_text = f"FPS: {draw_results.fps:.1f}"
        cv2.putText(frame, fps_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

# ==================== 8. HÀM CHÍNH XỬ LÝ WEBCAM ====================
def main():
    """Hàm chính xử lý webcam"""
    
    print("=" * 50)
    print("NHẬN DIỆN KÝ HIỆU NGÔN NGỮ KÝ HIỆU")
    print("=" * 50)
    
    # Khởi tạo models
    cnn_model = setup_models()
    detector = create_hand_detector()
    
    # Mở webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Không thể mở webcam!")
        sys.exit(1)
    
    # Lấy thông số camera
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"📷 Camera: {width}x{height} @ {fps:.1f} FPS")
    print("🎮 Hướng dẫn:")
    print("   - Đưa tay vào khung hình")
    print("   - Nhấn 'q' để thoát")
    print("   - Nhấn 'r' để reset thống kê")
    print("   - Nhấn 's' để lưu ảnh hiện tại")
    print("-" * 50)
    
    # Biến thống kê
    frame_count = 0
    detection_count = 0
    predictions = []
    
    # Tính FPS
    import time
    prev_time = time.time()
    fps_buffer = []
    
    print("🚀 Bắt đầu nhận diện...")
    
    try:
        while True:
            # Đọc frame từ webcam
            ret, frame = cap.read()
            if not ret:
                print("⚠  Không đọc được frame")
                break
            
            frame_count += 1
            
            # Lật frame (mirror)
            frame = cv2.flip(frame, 1)
            
            # Tính FPS
            curr_time = time.time()
            fps_value = 1.0 / (curr_time - prev_time)
            prev_time = curr_time
            
            fps_buffer.append(fps_value)
            if len(fps_buffer) > 10:
                fps_buffer.pop(0)
            
            avg_fps = sum(fps_buffer) / len(fps_buffer)
            draw_results.fps = avg_fps
            
            # Chuyển BGR sang RGB cho MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Tạo timestamp (miligiây)
            timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            
            # Tạo MediaPipe Image
            mp_image = vision.Image(image_format=vision.ImageFormat.SRGB, data=rgb_frame)
            
            # Phát hiện tay
            detection_result = detector.detect_for_video(mp_image, timestamp_ms)
            
            # Xử lý kết quả nếu phát hiện tay
            if detection_result.hand_landmarks:
                detection_count += 1
                
                for hand_landmarks in detection_result.hand_landmarks:
                    # Lấy bounding box
                    bbox = get_hand_bounding_box(hand_landmarks, frame.shape)
                    x1, y1, x2, y2 = bbox
                    
                    # Crop ảnh tay
                    hand_roi = frame[y1:y2, x1:x2]
                    
                    if hand_roi.size > 0:
                        # Tiền xử lý ảnh
                        processed_img = preprocess_hand_image(hand_roi)
                        
                        if processed_img is not None:
                            # Dự đoán với model CNN
                            predictions_array = cnn_model.predict(processed_img, verbose=0)
                            predicted_idx = np.argmax(predictions_array[0])
                            confidence = predictions_array[0][predicted_idx]
                            
                            # Lấy label
                            if predicted_idx < len(LABELS):
                                label = LABELS[predicted_idx]
                                predictions.append(label)
                            else:
                                label = '?'
                            
                            # Vẽ kết quả lên frame
                            draw_results(frame, bbox, label, confidence, hand_landmarks)
                            
                            # Hiển thị thông tin trong console (mỗi 30 frame)
                            if frame_count % 30 == 0:
                                print(f"Frame {frame_count}: Phát hiện '{label}' "
                                      f"(Độ tin cậy: {confidence:.1%})")
            
            # Vẽ thông tin thống kê
            stats_text = (f"Frame: {frame_count} | "
                         f"Phát hiện: {detection_count} | "
                         f"Tỷ lệ: {detection_count/frame_count:.1%}")
            cv2.putText(frame, stats_text, (10, height - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Hiển thị frame
            cv2.imshow("Sign Language Recognition - MediaPipe", frame)
            
            # Xử lý phím bấm
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):  # Thoát
                print("\n👋 Đang thoát...")
                break
            elif key == ord('r'):  # Reset thống kê
                frame_count = 0
                detection_count = 0
                predictions = []
                print("🔄 Đã reset thống kê")
            elif key == ord('s'):  # Lưu ảnh
                filename = f"capture_{frame_count}.jpg"
                cv2.imwrite(filename, frame)
                print(f"📸 Đã lưu ảnh: {filename}")
            elif key == ord('d'):  # Debug mode
                print(f"\n[DEBUG] Frame shape: {frame.shape}")
                print(f"[DEBUG] Predictions: {predictions[-5:] if predictions else 'None'}")
    
    except KeyboardInterrupt:
        print("\n⏹  Dừng bởi người dùng")
    finally:
        # Giải phóng tài nguyên
        print("\n📊 Thống kê cuối cùng:")
        print(f"   Tổng frame: {frame_count}")
        print(f"   Số lần phát hiện tay: {detection_count}")
        print(f"   Tỷ lệ phát hiện: {detection_count/frame_count:.1%}")
        
        if predictions:
            unique, counts = np.unique(predictions, return_counts=True)
            print(f"   Các ký hiệu đã nhận diện:")
            for char, count in zip(unique, counts):
                print(f"     {char}: {count} lần")
        
        cap.release()
        detector.close()
        cv2.destroyAllWindows()
        
        print("\n✅ Đã đóng tất cả tài nguyên")

# ==================== 9. CHẠY ỨNG DỤNG ====================
if __name__ == "__main__":
    main()