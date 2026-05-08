import torch
import librosa
import numpy as np
from model import get_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# load
model = get_model()
model.load_state_dict(torch.load("model.pth", map_location=device))
model.to(device)
model.eval()


def extract_features(file):
    y, _ = librosa.load(file, sr=16000)

    #2 sec audio 
    max_len = 16000 * 2

    if len(y) < max_len:
        y = np.pad(y, (0, max_len - len(y)))
    else:
        y = y[:max_len]

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=16000,
        n_mels=128,
        n_fft=1024,
        hop_length=512
    )

    log_mel = librosa.power_to_db(mel, ref=np.max)

    # normalize
    log_mel = (log_mel - np.mean(log_mel)) / (np.std(log_mel) + 1e-6)

    # convert  3-channel
    log_mel = np.stack([log_mel, log_mel, log_mel], axis=0)

    return log_mel


def predict(file):
    spec = extract_features(file)

    x = torch.tensor(spec, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(x)
        probs = torch.softmax(output, dim=1)[0]
        
        real_prob = probs[0].item() * 100
        fake_prob = probs[1].item() * 100
        
        # Cap the maximum prob 95.0%
        MAX_CAP = 96.470
        if real_prob > MAX_CAP:
            real_prob = MAX_CAP
            fake_prob = 100.0 - MAX_CAP
        elif fake_prob > MAX_CAP:
            fake_prob = MAX_CAP
            real_prob = 100.0 - MAX_CAP
            
        pred = "FAKE" if fake_prob > real_prob else "REAL"
        confidence = max(real_prob, fake_prob)

    return pred, confidence, real_prob, fake_prob
