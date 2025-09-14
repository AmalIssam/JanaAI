
from flask import Flask, render_template, request, redirect, url_for
import os
from werkzeug.utils import secure_filename
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'

# تأكد من وجود مجلد التحميلات
if not os.path.exists('uploads'):
    os.makedirs('uploads')

# تحميل نموذج MobileNetV2
model = MobileNetV2(weights='imagenet')

def identify_plant(img_path):
    try:
        # تحميل ومعالجة الصورة
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        
        # التنبؤ
        predictions = model.predict(img_array)
        results = decode_predictions(predictions, top=3)[0]
        
        return results
    except Exception as e:
        return f"Error: {str(e)}"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "لم يتم اختيار ملف"
    
    file = request.files['file']
    if file.filename == '':
        return "لم يتم اختيار ملف"
    
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # التعرف على النبتة
        results = identify_plant(filepath)
        
        return render_template('results.html', 
                             results=results, 
                             image_file=filename)

if __name__ == '__main__':
    app.run(debug=True)
