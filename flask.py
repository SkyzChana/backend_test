from flask import Flask, request, jsonify
from ultralytics import YOLO
from PIL import Image
import io

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024


model = YOLO("yolo11m.pt")


Allowed_type = ['png','jpg','jpeg']

def allowed_file(file):
    return '.' in file and file.rsplit('.', 1)[1].lower() in Allowed_type

@app.route('/', methods=['GET'])
def index():
    return "Flask backend is running"

@app.route('/upload', methods=["POST"])
def multipleDetect():
    file = request.files['file']
    if file and allowed_file(file.filename):
        image = Image.open(io.BytesIO(file.read())).convert("RGB")
        results = model.predict(image)

        cls_output_list=[]
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                cls_output_list.append(model.names[cls_id])
        if results[0].boxes is None or len(results[0].boxes.cls) == 0:
            return jsonify({
                "Status" : "Fail",
                "result_class" : "Nothing detected",
                "result_confident" : "Nothing detected"
            })
        else:
            return jsonify({
                "Status" : "Success",
                "result_class" : cls_output_list,
                "result_confident" : results[0].boxes.conf.tolist()
            })
    else:
        return jsonify({'error': 'file upload error'}), 400
    
@app.route('/upload_check_Best',methods=["POST"])
def bestDetect():
    file = request.files['file']
    if file and allowed_file(file.filename):
        image = Image.open(io.BytesIO(file.read())).convert("RGB")
        results = model.predict(image)
        best_conf_id = results[0].boxes.conf.argmax().item()
        cls_output = model.names[int(results[0].boxes.cls[best_conf_id])]
        cls_conf = float(results[0].boxes.conf[best_conf_id])

        if results[0].boxes is None or len(results[0].boxes.cls) == 0:
            return jsonify({
                "Status" : "Fail",
                "conf_id" : "Nothing detected",
                "result_class" : "Nothing detected",
                "result_confident" : "Nothing detected"
            })
        else:
            return jsonify({
                "Status" : "Success",
                "conf_id" : best_conf_id,
                "result_class" : cls_output,
                "result_confident" : cls_conf
            })
    else:
        return jsonify({'error': 'file upload error'}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=2569, debug=True)