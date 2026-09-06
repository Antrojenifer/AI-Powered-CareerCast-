# Model Card — CareerCast Career Classifier

## Model details
- **Name:** CareerCast multi-model career classifier
- **Version:** 4.0.0 (Milestone 2 models, Milestone 3–4 serving)
- **Type:** Multi-class classification (career domain)
- **Framework:** scikit-learn, XGBoost
- **Features:** TF-IDF skill text (+ degree/experience features where used)

## Intended use
Recommend likely career domains from user-provided skills / resume-derived skills for educational and internship demonstration.

## Training data
Historical career skill dataset (`dataset/career_dataset.csv`) with columns including skills, degree, experience, career label.

## Evaluation (Milestone 2 reference)
| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|-----|
| Logistic Regression | 96.0% | 95.5% | 96.0% | 95.7% |
| Random Forest | 94.0% | 93.5% | 94.0% | 93.7% |
| XGBoost | 91.0% | 90.5% | 91.0% | 90.7% |

Primary serving model: **Logistic Regression**.

## Limitations
- Not a substitute for professional career counselling.
- Skill vocabularies are finite; rare skills may be under-represented.
- Confidence scores are model probabilities, not job-offer likelihoods.

## Ethical considerations
Use for guidance only. Avoid discriminatory filtering based on protected attributes (not used as model features).
