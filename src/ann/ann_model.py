import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2
import numpy as np
import os

class ANNModel:
    def __init__(self, input_dim, num_classes):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.model = None
        self.history = None
        
    def build_model(self, hidden_layers=[256, 128, 64], dropout_rate=0.3, l2_reg=0.001):
        """
        Xây dựng mô hình ANN
        """
        self.model = Sequential()
        
        # Input layer
        self.model.add(Dense(hidden_layers[0], input_dim=self.input_dim, 
                           activation='relu', 
                           kernel_regularizer=l2(l2_reg)))
        self.model.add(BatchNormalization())
        self.model.add(Dropout(dropout_rate))
        
        # Hidden layers
        for units in hidden_layers[1:]:
            self.model.add(Dense(units, activation='relu', 
                               kernel_regularizer=l2(l2_reg)))
            self.model.add(BatchNormalization())
            self.model.add(Dropout(dropout_rate))
        
        # Output layer
        if self.num_classes == 2:
            self.model.add(Dense(1, activation='sigmoid'))
            loss = 'binary_crossentropy'
            metrics = ['accuracy']
        else:
            self.model.add(Dense(self.num_classes, activation='softmax'))
            loss = 'sparse_categorical_crossentropy'
            metrics = ['accuracy']
        
        # Compile model
        optimizer = Adam(learning_rate=0.001)
        self.model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
        
        print("Mô hình ANN đã được xây dựng:")
        self.model.summary()
        
        return self.model
    
    def train_model(self, X_train, y_train, X_val, y_val, 
                   epochs=100, batch_size=64, model_save_path='best_model.h5'):
        """
        Huấn luyện mô hình
        """
        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-7),
            ModelCheckpoint(model_save_path, monitor='val_accuracy', 
                          save_best_only=True, mode='max')
        ]
        
        # Training
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def evaluate_model(self, X_test, y_test):
        """
        Đánh giá mô hình trên test set
        """
        if self.model is None:
            raise ValueError("Mô hình chưa được huấn luyện!")
        
        test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        return test_loss, test_accuracy
    
    def predict(self, X):
        """
        Dự đoán với dữ liệu mới
        """
        return self.model.predict(X)
    
    def save_model(self, filepath):
        """
        Lưu mô hình
        """
        self.model.save(filepath)
        print(f"Mô hình đã được lưu tại: {filepath}")
    
    def load_model(self, filepath):
        """
        Load mô hình đã lưu
        """
        self.model = tf.keras.models.load_model(filepath)
        print(f"Mô hình đã được load từ: {filepath}")

def create_and_train_ann(X_train, X_val, X_test, y_train, y_val, y_test):
    """
    Hàm tiện ích để tạo và huấn luyện mô hình ANN
    """
    input_dim = X_train.shape[1]
    num_classes = len(np.unique(y_train))
    
    print(f"Input dimension: {input_dim}")
    print(f"Number of classes: {num_classes}")
    
    # Tạo mô hình
    ann = ANNModel(input_dim, num_classes)
    ann.build_model(hidden_layers=[512, 256, 128, 64], dropout_rate=0.4)
    
    # Huấn luyện
    history = ann.train_model(X_train, y_train, X_val, y_val, epochs=100)
    
    # Đánh giá
    test_loss, test_accuracy = ann.evaluate_model(X_test, y_test)
    
    return ann, history, test_loss, test_accuracy

if __name__ == "__main__":
    from preprocess_data import CICIDSPreprocessor
    
    # Tiền xử lý dữ liệu
    preprocessor = CICIDSPreprocessor()
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.preprocess_pipeline(
        csv_folder_path="..."
    )
    
    # Huấn luyện mô hình
    ann, history, test_loss, test_accuracy = create_and_train_ann(
        X_train, X_val, X_test, y_train, y_val, y_test
    )