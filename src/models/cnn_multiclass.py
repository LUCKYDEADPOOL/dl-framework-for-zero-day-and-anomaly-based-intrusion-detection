"""Compact multiclass 1D CNN for ordered, preprocessed network-flow features."""
import tensorflow as tf

def build_model(n_features, filters=(32,64), kernel_size=3, dense_units=64,
                dropout=0.2, learning_rate=0.001):
    if type(n_features) is not int or n_features<1:
        raise ValueError("n_features must be a positive integer")
    if len(filters)!=2 or any(type(v) is not int or v<1 for v in filters):
        raise ValueError("Exactly two positive convolution filter counts required")
    if type(kernel_size) is not int or kernel_size<1 or type(dense_units) is not int or dense_units<1 or not 0<=dropout<1 or not 0<learning_rate:
        raise ValueError("Invalid CNN hyperparameters")
    model=tf.keras.Sequential([
        tf.keras.Input(shape=(n_features,1),name="flow_features"),
        tf.keras.layers.Conv1D(filters[0],kernel_size,padding="same",activation="relu"),
        tf.keras.layers.MaxPooling1D(pool_size=2,padding="same"),
        tf.keras.layers.Conv1D(filters[1],kernel_size,padding="same",activation="relu"),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(dense_units,activation="relu"),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(8,activation="softmax",name="class_probabilities"),
    ],name="multiclass_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(),
                  metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    return model
