# CineSense AI

CineSense AI is a movie review sentiment analysis application
developed as part of the Group 5 MSc Business Analytics project.

## Features

- Single movie review sentiment analysis
- Batch sentiment analysis using CSV, Excel and TXT files
- Positive and negative sentiment classification
- Prediction confidence
- Downloadable batch prediction results
- GloVe word embeddings
- LSTM neural network

## Model

The application uses the original Group 5 LSTM sentiment
classification model trained using the Stanford IMDB movie
review dataset and GloVe word embeddings.

Classification threshold: 0.50

## Run locally

```bash
streamlit run streamlit_app.py