"""Small TensorFlow models. No flow-matching library is needed."""
import tensorflow as tf
from tensorflow.keras import Model, layers


def pilotnet_encoder(image_shape=(66, 200, 1)):
    """The five convolutions and 100/50/10 dense layers from 07_PilotNet.ipynb."""
    image = layers.Input(image_shape, name="image")
    x = image
    for filters, kernel, stride in [(24, 5, 2), (36, 5, 2), (48, 5, 2), (64, 3, 1), (64, 3, 1)]:
        x = layers.Conv2D(filters, kernel, strides=stride, padding="same", activation="relu")(x)
    x = layers.Dropout(.5)(x)
    x = layers.Flatten()(x)
    for units in [100, 50, 10]:
        x = layers.Dense(units, activation="relu")(x)
        x = layers.Dropout(.5)(x)
    return Model(image, x, name="pilotnet_encoder")


def regression_head(condition_dim):
    condition = layers.Input((condition_dim,), name="condition")
    x = condition
    for _ in range(3):
        x = layers.Dense(128, activation="elu")(x)
    return Model(condition, layers.Dense(60, name="trajectory")(x), name="regression_head")


def flow_head(condition_dim):
    condition = layers.Input((condition_dim,), name="condition")
    noisy_path = layers.Input((60,), name="noisy_trajectory")
    time = layers.Input((1,), name="flow_time")
    x = layers.Concatenate()([condition, noisy_path, time])
    for _ in range(3):
        x = layers.Dense(128, activation="elu")(x)
    velocity = layers.Dense(60, name="velocity")(x)
    return Model([condition, noisy_path, time], velocity, name="flow_head")


def euler_sample(model, condition, noise, steps=20):
    """x(0)=noise; integrate dx/dt=v(condition,x,t) to t=1, explicitly."""
    x = tf.convert_to_tensor(noise, tf.float32)
    condition = tf.convert_to_tensor(condition, tf.float32)
    history = [x]
    for step in range(steps):
        t = tf.fill((tf.shape(x)[0], 1), tf.cast(step / steps, tf.float32))
        x = x + model([condition, x, t], training=False) / steps
        history.append(x)
    return x, tf.stack(history)
