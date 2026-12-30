import time
from pathlib import Path

import numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter


def image_classification(img_path, model_path, labels,
                         top_k_results=3, apply_softmax=False):
    # Load image
    img = Image.open(img_path).convert("RGB")

    # Load model
    interpreter = Interpreter(model_path=model_path)
    interpreter.allocate_tensors()


    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

 
    print("\tInput shape:        {}".format(input_details[0]["shape"]))
    print("\tInput dtype:        {}".format(input_details[0]["dtype"]))
    print("\tInput quantization: {}".format(input_details[0]["quantization"]))


    img = img.resize((input_details[0]["shape"][1],
                      input_details[0]["shape"][2]))

    input_dtype = input_details[0]["dtype"]

    if input_dtype == np.uint8:
        input_data = np.expand_dims(np.array(img), axis=0)
    elif input_dtype == np.int8:
        scale, zero_point = input_details[0]["quantization"]
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = (img_array / scale + zero_point).clip(-128, 127).astype(np.int8)
        input_data = np.expand_dims(img_array, axis=0)
    else:  # float32
        input_data = np.expand_dims(np.array(img, dtype=np.float32), axis=0) / 255.0

    # Inference
    start_time = time.perf_counter()
    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()
    end_time = time.perf_counter()
    inference_time = (end_time - start_time) * 1000

    # Get predictions
    predictions = interpreter.get_tensor(output_details[0]["index"])[0]
    top_k_indices = np.argsort(predictions)[::-1][:top_k_results]

    # Handle output
    output_dtype = output_details[0]["dtype"]
    if output_dtype in [np.int8, np.uint8]:
        scale, zero_point = output_details[0]["quantization"]
        predictions = (predictions.astype(np.float32) - zero_point) * scale

    if apply_softmax:
        exp_preds = np.exp(predictions - np.max(predictions))
        probabilities = exp_preds / np.sum(exp_preds)
    else:
        probabilities = predictions

    print("\n\t[PREDICTION]        [Prob]\n")
    for i in range(top_k_results):
        print("\t{:20}: {:.1f}%".format(
            labels[top_k_indices[i]],
            probabilities[top_k_indices[i]] * 100))
    print("\n\tInference time: {:.1f}ms".format(inference_time))

    return top_k_indices, probabilities



labels = ["background", "parakeet", "robot"]


image_path = sorted(Path("data/testing").glob("robot.*"))[0]

model_paths = sorted(p for p in Path("models").iterdir()
                     if p.suffix in (".lite", ".tflite"))

print("Image: {}".format(image_path))
for model_path in model_paths:
    print("\n=== {} ===".format(model_path.name))
    image_classification(str(image_path), str(model_path), labels,
                         apply_softmax=False)
