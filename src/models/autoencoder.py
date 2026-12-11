"""Dense reconstruction network for standardized flow features."""
import tensorflow as tf

def build_model(n_features, encoder_units=(64,32), latent_units=16,
                dropout=0.1, learning_rate=0.001, l2=1e-5):
    if type(n_features) is not int or n_features<2:
        raise ValueError("Autoencoder requires at least two features")
    if not encoder_units or any(type(v) is not int or v<1 for v in encoder_units):
        raise ValueError("Encoder units must be positive integers")
    if type(latent_units) is not int or latent_units<1 or not 0<=dropout<1 or not 0<learning_rate or not 0<=l2:
        raise ValueError("Invalid autoencoder parameters")
    latent=min(latent_units,n_features-1)
    reg=tf.keras.regularizers.L2(l2)
    inp=tf.keras.Input((n_features,),name="flow_features")
    x=inp
    for i,units in enumerate(encoder_units):
        x=tf.keras.layers.Dense(units,activation="relu",kernel_regularizer=reg,name=f"encoder_{i}")(x)
    if dropout: x=tf.keras.layers.Dropout(dropout)(x)
    x=tf.keras.layers.Dense(latent,activation="relu",name="latent")(x)
    for i,units in enumerate(reversed(encoder_units)):
        x=tf.keras.layers.Dense(units,activation="relu",kernel_regularizer=reg,name=f"decoder_{i}")(x)
    out=tf.keras.layers.Dense(n_features,activation="linear",name="reconstruction")(x)
    model=tf.keras.Model(inp,out,name="flow_autoencoder")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),loss="mse")
    return model
