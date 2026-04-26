\# Multimodal Emotion Recognition



This project implements a \*\*multimodal emotion recognition system\*\* using both \*\*image (facial expressions)\*\* and \*\*audio (speech)\*\* data.



It compares multiple machine learning and deep learning models and provides a \*\*full evaluation pipeline\*\*, including a \*\*FastAPI backend\*\* and an \*\*interactive Next.js dashboard\*\*.



\---



\## 🚀 Features



\- Image-based emotion recognition (FER2013)

\- Audio-based emotion recognition (RAVDESS)

\- Models:

&#x20; - Logistic Regression (baseline)

&#x20; - CNN (images)

&#x20; - LSTM / GRU (audio)

&#x20; - 1D CNN (audio)

\- Metrics: Accuracy, Macro F1, Confusion Matrices

\- FastAPI backend + Next.js dashboard



\---



\## 📊 Results



\### 🟢 Best Models



\- \*\*Image:\*\* CNN  

&#x20; - Accuracy: \*\*58.00%\*\*  

&#x20; - Macro F1: \*\*49.99%\*\*



\- \*\*Audio:\*\* CNN1D  

&#x20; - Accuracy: \*\*77.82%\*\*  

&#x20; - Macro F1: \*\*77.03%\*\*



\---



\### 📈 Model Comparison



\#### Image



| Model | Accuracy | Macro F1 |

|------|--------|---------|

| Logistic Regression | 18.04% | 15.96% |

| CNN | 58.00% | 49.99% |



\#### Audio



| Model | Accuracy | Macro F1 |

|------|--------|---------|

| Logistic Regression | 65.79% | 65.33% |

| LSTM | 52.26% | 51.57% |

| GRU | 57.14% | 56.03% |

| CNN1D | \*\*77.82%\*\* | \*\*77.03%\*\* |



\---



\## ▶️ Usage



```bash

pip install -r requirements.txt

python train\_cnn.py

python train\_lstm\_audio.py

python evaluate.py


## 🌐 Dashboard



Backend:

```bash

cd dashboard\_backend

uvicorn main:app --reload

Frontend:



cd dashboard\_frontend

npm install

npm run dev



Open: http://localhost:3000





👉 This is \*\*important\*\* because:

\- Shows your project is runnable

\- Shows full-stack skills (very valuable)



\---



\### ✔ Keep this section

```md

\## 🎯 Key Insights



\- CNN significantly improves image-based performance over linear models  

\- CNN1D outperforms LSTM and GRU for audio  

\- Model performance depends heavily on input representation  

\- Audio modality performs better than image in this setup  


## 📎 Author



Digvijay Subba

