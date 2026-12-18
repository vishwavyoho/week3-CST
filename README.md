


Customer Support Ticket Classifier

Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning to classify customer support tickets based on category and priority.

Dataset Description

The dataset contains 600 unique synthetic customer support tickets generated using Python.

Dataset Features

- text: Customer support ticket description.
- category: Billing, Technical, Account, Refund and General.
- priority: Low, Medium and High.

Dataset Source

Self-generated synthetic dataset using predefined customer support issue templates and priority messages.

Data Preprocessing

- Converted text to lowercase.
- Removed leading and trailing whitespace.
- Removed duplicate tickets.
- Checked missing values and class balance.

Class Distribution

Category| Count
Billing| 120
Technical| 120
Account| 120
Refund| 120
General| 120

Priority| Count
Low| 200
Medium| 200
High| 200

Dataset Splitting

Dataset| Percentage| Samples
Training| 70%| 420
Validation| 15%| 90
Testing| 15%| 90

Stratified splitting is used to maintain category and priority class distributions.

Limitations

The dataset is synthetic and contains repeated language patterns. Therefore, model performance may be higher than on real-world customer support tickets.





Model Comparison

Two models were implemented for customer support ticket category classification.

Model| Test Accuracy| Macro F1| Training Time| Inference per Ticket
TF-IDF + Logistic Regression| 100%| 1.00| 49.20 s| 2.89 ms
DistilBERT| 100%| 1.00| 451.27 s| 528.06 ms

Model Selection

- Both models achieved equal accuracy and Macro F1.
- Logistic Regression required significantly less training time.
- Logistic Regression was approximately 183 times faster during test inference.
- It requires fewer computational resources and lower deployment costs.
- Therefore, Logistic Regression was selected for API deployment.

FastAPI Implementation

The application provides two REST API endpoints:

- GET /health: Checks application health and model availability.
- POST /predict: Predicts ticket category, priority and confidence.

Models are loaded once during application startup. Pydantic validates incoming requests and rejects empty text with HTTP status code 422.

Installation

pip install -r requirements.txt

Run the Application

python -m uvicorn app.main:app --reload

Swagger UI: http://127.0.0.1:8000/docs

Example API Commands

Health check:

curl http://127.0.0.1:8000/health

Ticket prediction (Bash):

curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"text":"I was charged twice. This is extremely urgent."}'

Automated Testing

python -m pytest tests/test_api.py -v

Five test cases are provided. Automated test execution is pending.

Limitations

The dataset contains synthetic support tickets with repeated language patterns. The achieved accuracy may not represent real-world performance.

Conclusion

The project demonstrates dataset preparation, NLP classification, transformer fine-tuning, model comparison and REST API deployment using FastAPI.
