from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np

app = Flask(__name__, static_folder='statics')

# Load the trained TensorFlow model
model = tf.keras.models.load_model('my_model.keras')

# Binary class labels for Breast Cancer dataset
class_labels = ['Malignant', 'Benign']

# The 30 Breast Cancer feature names (in order)
FEATURE_NAMES = [
    'mean_radius', 'mean_texture', 'mean_perimeter', 'mean_area',
    'mean_smoothness', 'mean_compactness', 'mean_concavity',
    'mean_concave_points', 'mean_symmetry', 'mean_fractal_dimension',
    'radius_se', 'texture_se', 'perimeter_se', 'area_se',
    'smoothness_se', 'compactness_se', 'concavity_se',
    'concave_points_se', 'symmetry_se', 'fractal_dimension_se',
    'worst_radius', 'worst_texture', 'worst_perimeter', 'worst_area',
    'worst_smoothness', 'worst_compactness', 'worst_concavity',
    'worst_concave_points', 'worst_symmetry', 'worst_fractal_dimension'
]

@app.route('/')
def home():
    return "Welcome to the Breast Cancer Classifier API!"

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            data = request.form
            # Parse all 30 features from the form
            features = [float(data[f]) for f in FEATURE_NAMES]
            input_data = np.array(features)[np.newaxis, ]

            # Predict (sigmoid output -> threshold at 0.5)
            prediction = model.predict(input_data)
            predicted_index = int(prediction[0][0] >= 0.5)
            predicted_class = class_labels[predicted_index]
            confidence = float(prediction[0][0]) if predicted_index == 1 else float(1 - prediction[0][0])

            return jsonify({
                "predicted_class": predicted_class,
                "confidence": round(confidence * 100, 2)
            })
        except Exception as e:
            return jsonify({"error": str(e)})

    elif request.method == 'GET':
        return render_template('predict.html', features=FEATURE_NAMES)

    else:
        return "Unsupported HTTP method"

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=4000)