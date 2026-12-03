# Enhanced Spam Email Detection Through Hybrid Machine Learning

Final-year project based on the selected base paper:
"Machine Learning Approach for Email Spam Detection" (2024)

## Project pipeline
1. Dataset validation
2. Text preprocessing
3. TF-IDF feature extraction
4. Feature selection
5. SVM training
6. XGBoost training
7. Hybrid SVM + XGBoost model
8. Evaluation and visualizations
9. Model saving
10. Application for new-email prediction

## Dataset
The currently selected dataset is stored at:
`dataset/raw/spam_detection_500_emails.csv`

Columns:
- `email_id`
- `text`
- `spam`

The current dataset uses `0/1` spam labels (0 = Normal/Ham, 1 = Spam).

## Run order
Start with:
`python src/01_dataset_check.py`

Then proceed through the numbered scripts. Do not train the final hybrid model until the hybrid strategy is finalized and documented.
