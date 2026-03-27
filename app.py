import os
import uuid
import threading
import torch
import torchvision.transforms as transforms
from flask import Flask, request, jsonify, send_file, render_template
from werkzeug.utils import secure_filename

BASE = os.path.dirname(os.path.abspath(__file__))

import sys
sys.path.insert(0, BASE)
from utils import load_image, get_model, get_features
from losses import content_loss, style_loss

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(BASE, 'uploads')
RESULT_FOLDER = os.path.join(BASE, 'results')
STYLE_FOLDER  = os.path.join(BASE, 'images', 'style')

jobs = {}
device = 'cuda' if torch.cuda.is_available() else 'cpu'


def run_nst(job_id, content_path, style_path, steps, style_weight):
    try:
        jobs[job_id] = {'status': 'running', 'progress': 0, 'error': None}

        model = get_model(device)
        for param in model.parameters():
            param.requires_grad_(False)

        content_img = load_image(content_path).to(device)
        style_img   = load_image(style_path).to(device)

        with torch.no_grad():
            content_feats = get_features(model, content_img)
            style_feats   = get_features(model, style_img)

        generated = content_img.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([generated], lr=0.01)

        for i in range(steps):
            optimizer.zero_grad()
            gen_feats = get_features(model, generated)
            c_loss = content_loss(gen_feats, content_feats)
            s_loss = style_loss(gen_feats, style_feats)
            total = c_loss + style_weight * s_loss
            total.backward()
            optimizer.step()
            jobs[job_id]['progress'] = int((i + 1) / steps * 100)

        # Save result
        result_path = os.path.join(RESULT_FOLDER, f'{job_id}.jpg')
        img = generated.squeeze(0).detach().cpu()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img = torch.clamp(img * std + mean, 0, 1)
        pil_img = transforms.ToPILImage()(img)
        pil_img.save(result_path, quality=95)

        jobs[job_id]['status'] = 'done'

    except Exception as e:
        jobs[job_id]['status'] = 'error'
        jobs[job_id]['error'] = str(e)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/generate', methods=['POST'])
def generate():
    content_file   = request.files.get('content')
    style_preset   = request.form.get('style_preset')
    style_file     = request.files.get('style')
    steps          = int(request.form.get('steps', 300))
    style_weight   = float(request.form.get('style_weight', 1e6))

    if not content_file:
        return jsonify({'error': 'No content image provided'}), 400

    job_id = str(uuid.uuid4())
    content_path = os.path.join(UPLOAD_FOLDER, f'{job_id}_content.jpg')
    content_file.save(content_path)

    if style_file and style_file.filename:
        style_path = os.path.join(UPLOAD_FOLDER, f'{job_id}_style.jpg')
        style_file.save(style_path)
    elif style_preset:
        style_path = os.path.join(STYLE_FOLDER, secure_filename(style_preset))
    else:
        return jsonify({'error': 'No style image provided'}), 400

    thread = threading.Thread(
        target=run_nst,
        args=(job_id, content_path, style_path, steps, style_weight),
        daemon=True
    )
    thread.start()

    return jsonify({'job_id': job_id})


@app.route('/status/<job_id>')
def get_status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({'error': 'Job not found'}), 404
    return jsonify(job)


@app.route('/result/<job_id>')
def get_result(job_id):
    job = jobs.get(job_id)
    if not job or job['status'] != 'done':
        return jsonify({'error': 'Not ready'}), 404
    return send_file(os.path.join(RESULT_FOLDER, f'{job_id}.jpg'), mimetype='image/jpeg')


@app.route('/styles')
def get_styles():
    files = [f for f in os.listdir(STYLE_FOLDER)
             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    return jsonify(files)


@app.route('/style-image/<filename>')
def serve_style(filename):
    return send_file(os.path.join(STYLE_FOLDER, secure_filename(filename)))


if __name__ == '__main__':
    print(f'Running on device: {device}')
    app.run(debug=False, port=5000)
