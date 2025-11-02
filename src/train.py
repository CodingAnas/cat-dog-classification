import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models

import matplotlib.pyplot as plt
import os

import dagshub
import mlflow
import mlflow.sklearn

os.environ["MLFLOW_TRACKING_USERNAME"]="CodingAnas"
os.environ["MLFLOW_TRACKING_PASSWORD"]=""

dagshub.init(repo_name="cat-dog-classification", repo_owner="CodingAnas", mlflow=True)

train_dir = "../CatsNDogs/training_set"

train_datagen = ImageDataGenerator(
    rescale=1./255, #to convert numbers from 0-255 to 0-1
    validation_split=0.2, #telling it to reserve 20% for validation as in train_test_split
    shear_range=0.2, #for like moving the image inwards from corners keeping center same as if we have images from different angles then it can narrow down to part which is imp for classification
    zoom_range=0.2, #zoom +-20%
    horizontal_flip=True #flip image left and right so no face angle may become an obstacle for classification
)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary', #cats and dogs to 0,1
    subset="training",
)

val_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(150, 150),
    batch_size=32,
    class_mode="binary",
    subset="validation"
)

model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(150, 150, 3)),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),
    layers.Dense(512, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

epoch=10
learn_rate=0.001
optimize = tf.keras.optimizers.Adam(learning_rate=learn_rate)

model.compile(
    loss="binary_crossentropy",
    optimizer=optimize,
    metrics=["accuracy"]
)

with mlflow.start_run():
    
    mlflow.log_param("epochs", epoch)
    mlflow.log_param("learning_rate", learn_rate)
    mlflow.log_param("batch_size", 32)
    mlflow.log_param("image_size", "150x150")

    history= model.fit(
        train_generator,
        epochs=epoch,
        validation_data=val_generator
    )

    final_acc = history.history["accuracy"][-1]
    final_val_acc = history.history["val_accuracy"][-1]
    final_loss = history.history["loss"][-1]
    final_val_loss = history.history["val_loss"][-1]

    mlflow.log_metric("train_accuracy", final_acc)
    mlflow.log_metric("val_accuracy", final_val_acc)
    mlflow.log_metric("train_loss", final_loss)
    mlflow.log_metric("val_loss", final_val_loss)

    model.save("model.h5")
    mlflow.log_artifact("./model.h5", artifact_path="model")