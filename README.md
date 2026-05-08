# Deepfake Audio Detection using CNN 🎙️

A deep learning-based web application that detects whether an uploaded audio file is REAL or FAKE using a Convolutional Neural Network (CNN) built with PyTorch and deployed using Streamlit.

---

# Features

- Upload `.wav`, `.mp3`, or `.ogg` audio files
- Detect REAL vs FAKE audio
- Mel Spectrogram-based audio preprocessing
- CNN-based deep learning model
- Streamlit web interface
- Real-time prediction with confidence score

---

# Tech Stack

- Python
- PyTorch
- Streamlit
- Librosa
- NumPy
- Scikit-learn
- Matplotlib

---

# Project Structure

```bash
deepfake-audio-detection/
│
├── app.py
├── model.py
├── predict.py
├── model.pth
├── requirements.txt
├── README.md
├── .gitignore
│
└── images/
    ├── ui.png
    ├── fake_result.png
    ├── real_result.png
    ├── cnn_architecture.png
    ├── ml_pipeline.png
    ├── preprocessing.png
    ├── mel_spectrogram_plot.png
    ├── waveform_plot.png
    ├── confusion_matrix.png
    ├── accuracy_graph.png
    └── loss_graph.png
