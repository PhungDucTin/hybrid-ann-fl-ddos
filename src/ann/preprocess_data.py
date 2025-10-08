import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class CICIDSPreprocessor:
    def __init__(self, sample_size=500000):  # Giảm sample size để an toàn
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = None
        self.sample_size = sample_size
        self.actual_label_column = ' Label'  # Sửa thành tên cột thực tế
        
    def load_and_clean_data(self, csv_folder_path):
        """
        Load và làm sạch dữ liệu từ thư mục CSV với bộ nhớ tối ưu
        """
        print("Đang load dữ liệu từ CSV files với chế độ tiết kiệm bộ nhớ...")
        
        import glob
        csv_files = glob.glob(f"{csv_folder_path}/*.csv")
        
        if not csv_files:
            raise ValueError("Không tìm thấy file CSV trong thư mục")
        
        # Đọc từng file và lấy mẫu
        sampled_dfs = []
        
        for file in csv_files:
            try:
                print(f"Đang xử lý: {file}")
                
                # Đọc với chunksize để tiết kiệm bộ nhớ
                chunk_size = 5000  # Giảm chunk size
                chunks = []
                
                for chunk in pd.read_csv(file, chunksize=chunk_size, low_memory=False):
                    # Lấy mẫu từ mỗi chunk
                    if len(chunk) > 0:
                        sample_size_per_chunk = max(1, int(self.sample_size * len(chunk) / 1000000))
                        sampled_chunk = chunk.sample(n=min(sample_size_per_chunk, len(chunk)), random_state=42)
                        chunks.append(sampled_chunk)
                
                if chunks:
                    file_df = pd.concat(chunks, ignore_index=True)
                    sampled_dfs.append(file_df)
                    print(f"Đã xử lý: {file} - Shape: {file_df.shape}")
                
            except Exception as e:
                print(f"Lỗi khi xử lý {file}: {e}")
                continue
        
        if not sampled_dfs:
            raise ValueError("Không thể load bất kỳ file nào")
        
        # Kết hợp và lấy mẫu tổng
        combined_df = pd.concat(sampled_dfs, ignore_index=True)
        
        # Lấy mẫu tổng thể nếu vẫn quá lớn
        if len(combined_df) > self.sample_size:
            combined_df = combined_df.sample(n=self.sample_size, random_state=42)
        
        print(f"Tổng dataset shape sau khi lấy mẫu: {combined_df.shape}")
        return combined_df
    
    def optimize_memory(self, df):
        """
        Tối ưu hóa bộ nhớ cho DataFrame
        """
        print("Đang tối ưu hóa bộ nhớ...")
        
        # Chuyển đổi kiểu dữ liệu để tiết kiệm bộ nhớ
        for col in df.select_dtypes(include=['float64']).columns:
            df[col] = pd.to_numeric(df[col], downcast='float')
        
        for col in df.select_dtypes(include=['int64']).columns:
            df[col] = pd.to_numeric(df[col], downcast='integer')
        
        return df
    
    def check_data_types(self, df):
        """
        Kiểm tra kiểu dữ liệu của các cột để debug
        """
        print("\nKiểm tra kiểu dữ liệu của các cột:")
        for col in df.columns:
            if col != self.actual_label_column:
                unique_vals = df[col].dropna().unique()
                sample = unique_vals[:3] if len(unique_vals) > 3 else unique_vals
                print(f"{col}: {df[col].dtype}, sample values: {sample}")
    
    def clean_dataset(self, df):
        """
        Làm sạch dataset với bộ nhớ tối ưu
        """
        print("Đang làm sạch dữ liệu...")
        
        # Xóa cột 'Unnamed: 0' nếu tồn tại
        if 'Unnamed: 0' in df.columns:
            df = df.drop(columns=['Unnamed: 0'])
            print("Đã xóa cột 'Unnamed: 0'")
        
        # Xóa các cột toàn NaN
        df = df.dropna(axis=1, how='all')
        
        # Xóa các cột không cần thiết - MỞ RỘNG DANH SÁCH
        columns_to_drop = [
            'Flow ID', ' Source IP', ' Source Port', ' Destination IP', 
            ' Destination Port', ' Protocol', ' Timestamp',
            # Thêm các cột có thể chứa text
            'Fwd Header Length', 'Bwd Header Length', 'Fwd Packets/s',
            'Bwd Packets/s', 'Packet Length Max', 'Packet Length Min',
            'Packet Length Variance', 'FIN Flag Count', 'SYN Flag Count',
            'RST Flag Count', 'PSH Flag Count', 'ACK Flag Count',
            'URG Flag Count', 'CWE Flag Count', 'ECE Flag Count',
            'Down/Up Ratio', 'Average Packet Size', 'Subflow Fwd Bytes',
            'Subflow Bwd Bytes', 'FWD Init Win Bytes', 'BWD Init Win Bytes',
            'Fwd Seg Size Min'
        ]
        
        # Chỉ xóa các cột tồn tại và không phải là cột nhãn
        existing_columns_to_drop = [col for col in columns_to_drop 
                                  if col in df.columns and col != self.actual_label_column]
        df = df.drop(columns=existing_columns_to_drop, errors='ignore')
        
        # QUAN TRỌNG: Xóa tất cả các cột non-numeric trừ cột nhãn
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        non_numeric_columns = [col for col in df.columns 
                              if col not in numeric_columns and col != self.actual_label_column]
        
        if non_numeric_columns:
            print(f"Đang xóa các cột non-numeric: {non_numeric_columns}")
            df = df.drop(columns=non_numeric_columns)
        
        print(f"Các cột còn lại: {len(df.columns)}")
        print(f"Cột nhãn: '{self.actual_label_column}'")
        
        # Xử lý missing values
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # Chỉ chọn các cột numeric để fillna (trừ cột nhãn)
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        numeric_columns = [col for col in numeric_columns if col != self.actual_label_column]
        
        # Fill NA với giá trị nhỏ để tránh tốn bộ nhớ
        for col in numeric_columns:
            df[col] = df[col].fillna(0)
        
        # Xóa các hàng còn thiếu dữ liệu quan trọng
        df = df.dropna()
        
        # Tối ưu hóa bộ nhớ
        df = self.optimize_memory(df)
        
        print(f"Shape sau khi làm sạch: {df.shape}")
        return df
    
    def encode_labels(self, df):
        """
        Mã hóa nhãn thành số
        """
        if self.actual_label_column in df.columns:
            # Hiển thị phân phối nhãn trước khi encode
            print("Phân phối nhãn gốc:")
            print(df[self.actual_label_column].value_counts())
            
            df[self.actual_label_column] = self.label_encoder.fit_transform(df[self.actual_label_column])
            print(f"Classes: {self.label_encoder.classes_}")
            print(f"Label distribution sau encode:\n{df[self.actual_label_column].value_counts()}")
        else:
            raise ValueError(f"Không tìm thấy cột nhãn '{self.actual_label_column}'")
        return df
    
    def feature_selection(self, df, top_k=25):
        """
        Lựa chọn đặc trưng với tính toán hiệu quả
        """
        if self.actual_label_column in df.columns:
            # Tính correlation trên mẫu nhỏ để tiết kiệm bộ nhớ
            sample_size = min(20000, len(df))
            sample_df = df.sample(n=sample_size, random_state=42)
            
            correlation = sample_df.corr()[self.actual_label_column].abs().sort_values(ascending=False)
            # Chọn top features
            selected_features = correlation.head(top_k + 1).index.tolist()
            selected_features.remove(self.actual_label_column)
            self.feature_columns = selected_features
            print(f"Đã chọn {len(selected_features)} features")
            print("Top features:", selected_features[:10])  # In 10 features đầu
        else:
            raise ValueError(f"Không tìm thấy cột nhãn '{self.actual_label_column}'")
        
        return df
    
    def split_data(self, df, test_size=0.2, val_size=0.2):
        """
        Chia dữ liệu thành train, validation và test sets
        """
        if self.actual_label_column not in df.columns:
            raise ValueError(f"Không tìm thấy cột nhãn '{self.actual_label_column}'")
            
        X = df[self.feature_columns] if self.feature_columns else df.drop(columns=[self.actual_label_column])
        y = df[self.actual_label_column]
        
        # Chia train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Chia train/validation từ train set
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_size, random_state=42, stratify=y_train
        )
        
        # Chuẩn hóa dữ liệu
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"Train set: {X_train_scaled.shape}")
        print(f"Validation set: {X_val_scaled.shape}")
        print(f"Test set: {X_test_scaled.shape}")
        
        return (X_train_scaled, X_val_scaled, X_test_scaled, 
                y_train, y_val, y_test)
    
    def preprocess_pipeline(self, csv_folder_path):
        """
        Pipeline tiền xử lý hoàn chỉnh cho dataset lớn
        """
        try:
            # Load data với bộ nhớ tối ưu
            df = self.load_and_clean_data(csv_folder_path)
            
            # Thêm kiểm tra kiểu dữ liệu để debug
            self.check_data_types(df)
            
            # Clean data
            df = self.clean_dataset(df)
            
            # Encode labels
            df = self.encode_labels(df)
            
            # Feature selection
            df = self.feature_selection(df, top_k=20)
            
            # Split data
            X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(df)
            
            return X_train, X_val, X_test, y_train, y_val, y_test
            
        except Exception as e:
            print(f"Lỗi trong quá trình tiền xử lý: {e}")
            raise

# Example usage
if __name__ == "__main__":
    preprocessor = CICIDSPreprocessor(sample_size=100000)  # Bắt đầu với 100K samples
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.preprocess_pipeline(
        csv_folder_path="..."
    )