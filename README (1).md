# Netflix Movie vs TV Show Classifier + Interactive Dashboard

A machine learning project that predicts whether a Netflix title is a **Movie** or a **TV Show** from its metadata, together with an interactive dark-theme analytics dashboard where you can explore the data and try the model live in the browser.

**Model accuracy: ~95.3%** (5-fold cross-validation, leakage-free).

---

## What the model does

Given a title's metadata, the model outputs the probability that it is a Movie or a TV Show.

| Input feature   | Type        | Example            |
|-----------------|-------------|--------------------|
| `title`         | text        | `Ganglands`        |
| `director`      | text        | `Julien Leclercq`  |
| `country`       | text        | `France`           |
| `rating`        | text        | `TV-MA`            |
| `release_year`  | number      | `2021`             |
| `added_year`    | number      | `2021`             |
| `added_month`   | number 1-12 | `9`                |

**Output:** `Movie` or `TV Show` (plus a probability with `predict_proba`).

### Important: data leakage was removed
The raw dataset has a `duration` column ("90 min" for movies, "2 Seasons" for TV shows) and a `listed_in` column that contains words such as "TV Shows" and "Movies". Both reveal the answer directly, which gave an unrealistic ~99.8% accuracy. They are **excluded** from the model, which gives the real, honest accuracy of ~95%.

### Pipeline
1. Parse `date_added` into `added_year` and `added_month`.
2. Numeric features: median imputation, then `RobustScaler`.
3. Categorical features: most-frequent imputation, then `OneHotEncoder(handle_unknown="ignore")`.
4. Model: `LogisticRegression(C=1, class_weight="balanced")`, tuned with `GridSearchCV` (5-fold).

### Results (20% hold-out test set)

| Model                          | Accuracy |
|--------------------------------|----------|
| Logistic Regression            | 94.9%    |
| SVM                            | 94.8%    |
| Decision Tree                  | 94.8%    |
| Random Forest                  | 95.1%    |
| KNN                            | 88.5%    |
| **Logistic Regression (tuned)**| **95.3%** (CV) |

Logistic Regression was kept as the final model: it matches Random Forest, but it is simpler, faster and easy to interpret.

---

## Repository contents

| File                    | Description                                              |
|-------------------------|----------------------------------------------------------|
| `Task_02.ipynb`         | Full notebook: cleaning, training, comparison, tuning    |
| `Dataset.csv`           | Netflix titles dataset (8,790 rows)                      |
| `Best_Model.pkl`        | Saved scikit-learn pipeline (preprocessing + model)      |
| `Netflix_Dashboard.html`| Interactive dashboard with a live Predict panel          |
| `Netflix_Clean_Data.xlsx`| Cleaned data, summary tables and predictions            |

---

## How to use the model (Python)

```bash
pip install scikit-learn==1.6.1 pandas joblib
```

> The pickle was saved with **scikit-learn 1.6.1**. Loading it with a different version may fail or give warnings, so install the same version (or re-run the notebook to regenerate it).

```python
import joblib
import pandas as pd

model = joblib.load("Best_Model.pkl")

new_title = pd.DataFrame([{
    "title": "My New Show",
    "director": "Julien Leclercq",
    "country": "France",
    "rating": "TV-MA",
    "release_year": 2021,
    "added_year": 2021,
    "added_month": 9,
}])

print(model.predict(new_title))          # ['TV Show']
print(model.predict_proba(new_title))    # [[P(Movie), P(TV Show)]]
print(model.classes_)                    # ['Movie' 'TV Show']
```

The saved object is a full `Pipeline`, so you pass **raw** columns. No manual scaling or encoding is needed.

Only load pickle files from sources you trust.

---

## How to use the dashboard

Open `Netflix_Dashboard.html` in any modern browser. It works offline and needs no installation.

- **Filters** at the top (type, country, genre) and **click any chart element** (a year point, a genre bar, a country bar, a rating slice) to filter the whole dashboard.
- **Search** a title and **click a row** to see the model's prediction for it, its confidence, and whether it was correct.
- **Predict a title** (red button): enter a director, country, rating and dates, then press *Predict* to get a Movie / TV Show answer with a breakdown of which inputs pushed the result.

The predictions in the table are *out-of-fold* (every title is scored by a model that never saw it), so they reflect real performance. The Predict panel runs the logistic regression directly in the browser using the model's exported coefficients. The `title` field is ignored for new titles, since the model has never seen them.

### Host it for free with GitHub Pages
Rename `Netflix_Dashboard.html` to `index.html`, then go to *Settings > Pages*, choose the `main` branch and save. Your dashboard will be live at `https://<your-username>.github.io/<repo-name>/`.

---

## Using it in Power BI
Load `Netflix_Clean_Data.xlsx` (sheet `Data`) with *Get Data > Excel*. It already contains `Predicted_Type`, `Prob_Movie`, `Prob_TVShow` and `Prediction_Confidence`, so you can build the same visuals and cards there.

---

## Limitations
- Uses only 7 metadata fields, so ~5% of titles are misclassified (TV Shows are the harder class, around 91% recall).
- Director and title are high-cardinality text, and a title or director never seen in training carries no signal.
- Possible improvements: TF-IDF on the title text, genre information without the leaking keywords, and probability calibration.

## Author
Yousef madin | [LinkedIn](https://www.linkedin.com/in/yousef-madin-a902a8372?utm_source=share_via&utm_content=profile&utm_medium=member_android) | [GitHub](https://github.com/yousef99code)
