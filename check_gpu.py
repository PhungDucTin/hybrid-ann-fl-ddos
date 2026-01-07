import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Tắt oneDNN để tránh xung đột
import tensorflow as tf
print("TensorFlow version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))
print("All Devices:", tf.config.list_physical_devices())
if tf.config.list_physical_devices('GPU'):
    print("GPU is ready for training!")
else:
    print("GPU not detected - check installation.")