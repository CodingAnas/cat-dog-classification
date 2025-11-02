from flask import Flask, request, render_template
import numpy as np
import os
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

app = Flask(__name__)

# run_id="9772b85b378344cf931a88ba8cff3ea9"
# run_id2="b450168f29554eafb34efa3a8457a1fe"
# artifact_path ="model/model.h5"

# model_uri = f"runs:/{run_id}/{artifact_path}"
# model_uri2 = f"runs:/{run_id2}/{artifact_path}"

# model = mlflow.keras.load_model(model_uri)
# model2 = mlflow.keras.load_model(model_uri2)

#cant do above way as keras.load_model wont work

model = load_model("./src/models/model.h5")

classes = {0: "cat", 1: "dog"}

def prepare_image(path):
    img = image.load_img(path, target_size=(150, 150))
    image_array = image.img_to_array(img)
    image_array = np.expand_dims(image_array, axis=0)
    image_array /= 255.0
    return image_array

@app.route("/")
def show_form():
    return render_template("form.html")

@app.route("/submit", methods=["POST"])
def handle_req():
    file = request.files["image"]
    file_path = "temp.jpg"
    file.save(file_path)
    image_data = prepare_image(file_path)

    pred = model.predict(image_data)

    label = classes[int(round(pred[0][0]))]

    os.remove(file_path)

    return render_template("handle.html", data=label)


if __name__=="__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)