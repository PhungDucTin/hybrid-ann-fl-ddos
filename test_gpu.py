import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import numpy as np

X = np.random.rand(1000, 20)
y = np.random.randint(0, 2, 1000)
model = Sequential([Dense(64, activation='relu', input_shape=(20,)), Dense(1, activation='sigmoid')])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

with tf.device('/GPU:0'):
    history = model.fit(X, y, epochs=1, batch_size=256, verbose=1)

print("Training completed on GPU!")