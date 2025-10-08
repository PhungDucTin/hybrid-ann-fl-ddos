import sys
import os
import pickle

# Thêm đường dẫn gốc vào sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

try:
    # Thử import trực tiếp từ các file trong cùng thư mục
    from preprocess_data import CICIDSPreprocessor
    from ann_model import create_and_train_ann
    from evaluate_ann import ANNEvaluator
    print("✅ Đã import modules thành công!")
except ImportError as e:
    print(f"❌ Lỗi import: {e}")
    sys.exit(1)

def main():
    print("=== HỆ THỐNG PHÁT HIỆN XÂM NHẬP SỬ DỤNG ANN ===")
    
    # Bước 1: Tiền xử lý dữ liệu
    print("\n1. Đang tiền xử lý dữ liệu...")
    preprocessor = CICIDSPreprocessor(sample_size=5000000)
    
    try:
        # Tìm đường dẫn dataset
        csv_folder_path = "csv-01-12"
        if not os.path.exists(csv_folder_path):
            csv_folder_path = "../csv-01-12"
        if not os.path.exists(csv_folder_path):
            # Nếu không tìm thấy, hỏi người dùng
            csv_folder_path = input("Nhập đường dẫn đến thư mục csv-01-12: ")
        
        print(f"Đang sử dụng dataset từ: {csv_folder_path}")
        
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.preprocess_pipeline(
            csv_folder_path=csv_folder_path
        )
        
        # Lưu preprocessor để sử dụng sau
        with open('preprocessor.pkl', 'wb') as f:
            pickle.dump(preprocessor, f)
        
        print("✅ Tiền xử lý dữ liệu hoàn tất!")
        
    except Exception as e:
        print(f"❌ Lỗi khi tiền xử lý dữ liệu: {e}")
        return
    
    # Bước 2: Huấn luyện mô hình ANN
    print("\n2. Đang huấn luyện mô hình ANN...")
    try:
        ann, history, test_loss, test_accuracy = create_and_train_ann(
            X_train, X_val, X_test, y_train, y_val, y_test
        )
        
        # Lưu mô hình
        ann.save_model('intrusion_detection_ann.h5')
        print("✅ Huấn luyện mô hình hoàn tất!")
        
    except Exception as e:
        print(f"❌ Lỗi khi huấn luyện mô hình: {e}")
        return
    
    # Bước 3: Đánh giá mô hình
    print("\n3. Đang đánh giá mô hình...")
    try:
        evaluator = ANNEvaluator(ann, preprocessor)
        evaluator.comprehensive_evaluation(X_test, y_test, history)
        print("✅ Đánh giá mô hình hoàn tất!")
        
    except Exception as e:
        print(f"❌ Lỗi khi đánh giá mô hình: {e}")
        return
    
    print("\n🎉 Quá trình hoàn tất! Mô hình đã sẵn sàng để sử dụng.")

if __name__ == "__main__":
    main()