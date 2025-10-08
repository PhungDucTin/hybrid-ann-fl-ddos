import flwr as fl 
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from datetime import datetime
import numpy as np
import yaml
import logging
from pathlib import Path

# Thiết lập logging
logging.basicConfig(
    filename=Path("D:/DoAnChuyenNganh/hybrid-ann-fl-ddos/logs/client_logs") / f"client_{datetime.now().strftime('%Y-%m-%d')}.log", level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

class DDoSClient(fl.client.NumPyClient):
    def __init__(self, cid, model, train_data, val_data, epochs=5, batch_size=32):
        self.cid = cid
        self.model = model
        self.train_data = train_data
        self.val_data = val_data
        self.epochs = epochs
        self.batch_size = batch_size
        
    def get_parameters(self, config):
        return self.model.get_weights()
    
    def fit(self, parameters, config):
        self.model.set_weights(parameters)
        self.model.fit(
            self.train_data[0],
            self.train_data[1],
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=0
        )
        logger.info(f"Client {self.cid} finished training")
        return self.model.get_weights(), len(self.train_data[0]), {}
    
    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        loss, accuracy = self.model.evaluate(self.val_data[0], self.val_data[1], verbose=0)
        logger.info(f"Client {self.cid} evaluation - Loss:{loss}, Accuracy: {accuracy}")
        return loss, len(self.val_data[0]), {"accuracy": accuracy}
    
def load_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)
    
def main(cid):
    #Tắt cảnh báo TensorFlow
    import os 
    os.environ['TF_ENABLE-ONEDNN_OPTS'] = '0'
    tf.get_logger().setLevel('ERROR')
    #Tạo mô hình dummy (sẽ thay bằng ANN từ P1)
    model = Sequential([
        Dense(64, activation='relu', input_shape=(15,)), 
        #Giả sử 15 features
        Dense(1, activation='sigmoid') 
    ])
    model.compile(optimizer='adam', 
    loss='binary_crossentropy', metrics=['accuracy'])
    
    #Dữ liệu giả lập (sẽ thay bằng CICIDS2019 từ P1
    train_data = (np.random.rand(1000, 15), np.random.randint(0, 2, 1000))
    val_data = (np.random.rand(200, 15), np.random.randint(0, 2, 200))
    
    #Load cấu hình
    config = load_config("D:/DoAnChuyenNganh/hybrid-ann-fl-ddos/config/client_config.yaml")["client"]
    
    #Khởi tạo client
    client = DDoSClient(
        cid=cid, 
        model=model, 
        train_data=train_data, 
        val_data=val_data,
        epochs=config["epochs"],
        batch_size=config["batch_size"]
        )
    fl.client.start_numpy_client(
        server_address="localhost:8080",
        client=client,
    )
    
if __name__ == "__main__":
    import sys
    cid = sys.argv[1] if len (sys.argv) > 1 else "1"
    main(f"client_{cid}") 