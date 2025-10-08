import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import pandas as pd

class ANNEvaluator:
    def __init__(self, model, preprocessor):
        self.model = model
        self.preprocessor = preprocessor
        
    def plot_training_history(self, history):
        """
        Vẽ đồ thị quá trình huấn luyện
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot loss
        ax1.plot(history.history['loss'], label='Training Loss')
        ax1.plot(history.history['val_loss'], label='Validation Loss')
        ax1.set_title('Model Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        
        # Plot accuracy
        ax2.plot(history.history['accuracy'], label='Training Accuracy')
        ax2.plot(history.history['val_accuracy'], label='Validation Accuracy')
        ax2.set_title('Model Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        
        plt.tight_layout()
        plt.show()
    
    def generate_classification_report(self, X_test, y_test):
        """
        Tạo báo cáo phân loại chi tiết
        """
        y_pred = self.model.predict(X_test)
        
        if y_pred.shape[1] == 1:  # Binary classification
            y_pred_classes = (y_pred > 0.5).astype(int).flatten()
        else:  # Multi-class classification
            y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Classification report
        print("Classification Report:")
        print(classification_report(y_test, y_pred_classes, 
                                  target_names=self.preprocessor.label_encoder.classes_))
        
        return y_pred_classes
    
    def plot_confusion_matrix(self, y_test, y_pred_classes):
        """
        Vẽ ma trận nhầm lẫn
        """
        cm = confusion_matrix(y_test, y_pred_classes)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.preprocessor.label_encoder.classes_,
                   yticklabels=self.preprocessor.label_encoder.classes_)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()
        
        return cm
    
    def calculate_additional_metrics(self, y_test, y_pred_classes):
        """
        Tính toán các metrics bổ sung
        """
        from sklearn.metrics import precision_score, recall_score, f1_score
        
        precision = precision_score(y_test, y_pred_classes, average='weighted')
        recall = recall_score(y_test, y_pred_classes, average='weighted')
        f1 = f1_score(y_test, y_pred_classes, average='weighted')
        
        metrics_df = pd.DataFrame({
            'Metric': ['Precision', 'Recall', 'F1-Score'],
            'Score': [precision, recall, f1]
        })
        
        print("\nAdditional Metrics:")
        print(metrics_df)
        
        return metrics_df
    
    def plot_roc_curve(self, X_test, y_test):
        """
        Vẽ đường ROC (cho binary classification)
        """
        if len(self.preprocessor.label_encoder.classes_) == 2:
            y_pred_proba = self.model.predict(X_test)
            
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            roc_auc = auc(fpr, tpr)
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC curve (AUC = {roc_auc:.2f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('Receiver Operating Characteristic (ROC) Curve')
            plt.legend(loc="lower right")
            plt.show()
            
            return roc_auc
        else:
            print("ROC curve chỉ hỗ trợ binary classification")
            return None
    
    def comprehensive_evaluation(self, X_test, y_test, history):
        """
        Đánh giá toàn diện mô hình
        """
        print("=== ĐÁNH GIÁ MÔ HÌNH ANN ===")
        
        # Plot training history
        self.plot_training_history(history)
        
        # Generate predictions and classification report
        y_pred_classes = self.generate_classification_report(X_test, y_test)
        
        # Plot confusion matrix
        cm = self.plot_confusion_matrix(y_test, y_pred_classes)
        
        # Calculate additional metrics
        metrics_df = self.calculate_additional_metrics(y_test, y_pred_classes)
        
        # Plot ROC curve (if binary)
        roc_auc = self.plot_roc_curve(X_test, y_test)
        
        # Final evaluation
        test_loss, test_accuracy = self.model.model.evaluate(X_test, y_test, verbose=0)
        print(f"\n=== KẾT QUẢ CUỐI CÙNG ===")
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        if roc_auc:
            print(f"ROC AUC: {roc_auc:.4f}")

def evaluate_saved_model(model_path, preprocessor_path, X_test, y_test):
    """
    Đánh giá mô hình đã lưu
    """
    import pickle
    from ann_model import ANNModel
    
    # Load preprocessor
    with open(preprocessor_path, 'rb') as f:
        preprocessor = pickle.load(f)
    
    # Load model
    ann = ANNModel(X_test.shape[1], len(np.unique(y_test)))
    ann.load_model(model_path)
    
    # Evaluate
    evaluator = ANNEvaluator(ann, preprocessor)
    
    # For this example, we don't have history, so we skip plotting training history
    y_pred_classes = evaluator.generate_classification_report(X_test, y_test)
    evaluator.plot_confusion_matrix(y_test, y_pred_classes)
    evaluator.calculate_additional_metrics(y_test, y_pred_classes)

if __name__ == "__main__":
    from preprocess_data import CICIDSPreprocessor
    from ann_model import create_and_train_ann
    
    # Tiền xử lý và huấn luyện
    preprocessor = CICIDSPreprocessor()
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.preprocess_pipeline(
        csv_folder_path="..."
    )
    
    ann, history, test_loss, test_accuracy = create_and_train_ann(
        X_train, X_val, X_test, y_train, y_val, y_test
    )
    
    # Đánh giá
    evaluator = ANNEvaluator(ann, preprocessor)
    evaluator.comprehensive_evaluation(X_test, y_test, history)