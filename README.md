# 🎓 Student Placement Predictor (Flask & Docker)

An end-to-end machine learning web app that predicts a student's campus
placement outcome based on academic and skill-related inputs. Built with
Flask and a scikit-learn RandomForestClassifier, and fully containerized
with Docker for easy deployment.

## 🚀 Features

- Predicts **Placed / Not Placed** with a confidence percentage
- Clean, responsive single-page form UI
- RandomForestClassifier trained on a synthetic (but realistic) dataset
- Dockerized for one-command deployment anywhere (Render, Railway, etc.)
- Simple `/health` endpoint for uptime checks

## 🧠 Model Inputs

| Feature | Range |
|---|---|
| CGPA | 0 - 10 |
| Communication Skills | 0 - 10 |
| Resume Score | 0 - 10 |
| Coding Score | 0 - 10 |
| Placement Drive Attendance | 0 - 100% |
| Internships completed | 0+ |

## 🛠 Tech Stack

- Python 3.10
- Flask + Gunicorn
- scikit-learn, pandas, numpy
- Docker

## 📂 Project Structure

```
placement_predictor/
├── app.py                     # Flask application
├── train_model.py             # Trains & saves the ML model
├── placement_model.pkl        # Pre-trained model
├── student_placement_data.csv # Synthetic training dataset
├── requirements.txt
├── Dockerfile
├── templates/
│   └── index.html
└── static/
    └── style.css
```

## ▶️ Run Locally (without Docker)

```bash
pip install -r requirements.txt
python train_model.py      # optional: regenerate the model
python app.py
```
Visit `http://localhost:5000`

## 🐳 Run with Docker

```bash
docker build -t placement-predictor .
docker run -p 5000:5000 placement-predictor
```
Visit `http://localhost:5000`

## ☁️ Deploy on Render

1. Push this repo to GitHub.
2. Create a new **Web Service** on [Render](https://render.com), connect the repo.
3. Render auto-detects the `Dockerfile` and deploys it.
4. Once live, you'll get a public URL like:
   `https://student-placement-predictor.onrender.com`

## 📈 Model Performance

The RandomForestClassifier achieves ~85-87% accuracy on a held-out test
split of the synthetic dataset (see `train_model.py` for training/evaluation
code).

## 📄 License

This project is provided for educational purposes.
