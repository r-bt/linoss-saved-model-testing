import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load the saved model
model_path = './linoss_mnist_saved_model'
model = tf.saved_model.load(model_path)

print("Model loaded successfully!")
print(f"Available functions: {list(model.signatures.keys())}")

from datasets import MNISTSeq

test_dataset = MNISTSeq(root="../../data_dir", train=False, download=True)

infer = model.signatures['serving_default']

correct = 0

num = 1

for i in range(num):
    sample = test_dataset.data[i]
    label = test_dataset.labels[i]
    
    # Perform inference
    tf_test_input = tf.constant(sample, dtype=tf.float32)
    predictions = infer(tf_test_input)

    output_key = list(predictions.keys())[0]
    output = np.argmax(predictions[output_key].numpy())

    if output == label:
        correct += 1
    
accuracy = correct / num
print(f"Accuracy over {num} samples: {accuracy * 100:.2f}%")