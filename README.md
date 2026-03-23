# Applied AI Portfolio by Nduka Nwagbo

Welcome to my Applied AI repository. This collection of projects demonstrates my approach to solving complex machine learning challenges across different domains—from time-series forecasting of physiological data to computer vision and natural language processing. 

Each project prioritizes rigorous data handling, thoughtful feature engineering, and algorithm optimization over plug-and-play solutions.

---

## 1. A Rigorous Machine Learning Approach to Heart-Rate Forecasting
**Notebook:** [heartrate_forecast.ipynb](https://github.com/Nduka99/AppliedAl/blob/main/heartrate_forecast.ipynb)

### Overview
[cite_start]This project tackles the difficult task of forecasting a patient's heart rate 20 minutes ahead using only 226 minutes of wearable-sensor data[cite: 464]. [cite_start]The raw data presented significant ethical and technical challenges, including severe sensor errors and missing oximeter readings[cite: 498, 499]. 

### Methodology & Results
* [cite_start]**Data Cleaning:** Impossible values were replaced with NaNs and backfilled using oximeter pulse data as a biologically consistent proxy, while remaining gaps were filled with a 5-minute cubic spline interpolation[cite: 503, 504].
* [cite_start]**Feature Engineering:** Constructed 36 features across 9 clinically driven groups, eventually using Mutual Information to select the top 12 features for the K-Nearest Neighbor (KNN) model[cite: 506, 508, 509]. 
* [cite_start]**Optimization:** The most impactful optimization was restricting the KNN model's memory to a localized window of the most recent 45 minutes of patient history, preventing older, differing physiological states from contaminating the prediction[cite: 625, 636].
* [cite_start]**Performance:** Achieved a highly accurate, physiologically plausible forecast with an RMSE of 5.36[cite: 649].

---

## 2. The Cat vs Dog Machine Learning Classification Challenge
**Notebook:** [imgprocessing.ipynb](https://github.com/Nduka99/AppliedAl/blob/main/imgprocessing.ipynb)

### Overview
[cite_start]Can traditional machine learning models tell a cat from a dog without relying on automated CNNs[cite: 278, 281]? [cite_start]Using a dataset of 10,000 evenly split images, I set a strict target of achieving at least 80% accuracy and F1 score[cite: 279]. 

### Methodology & Results
* [cite_start]**Feature Engineering:** Generated 10,221 hardcoded features spanning 8-dimensional families, including HOG for shape silhouettes, LBP and Gabor for fur texture, and Hu moments for pose-invariant geometry[cite: 281, 282].
* [cite_start]**The PCA Bottleneck:** Initial model baselines failed to reach the 80% mark[cite: 312]. [cite_start]An investigation revealed that applying PCA compression rotated the feature space, which fundamentally conflicted with the axis-aligned splits required by tree-based algorithms[cite: 356].
* [cite_start]**Optimization:** Discarding PCA and feeding the raw high-dimensional features directly into the tree-based models drastically improved performance[cite: 379].
* [cite_start]**Performance:** The improved XGBoost model exceeded the project goal, delivering an accuracy of 0.8033 and an F1 Macro of 0.8032[cite: 428]. 

---

## 3. Optimizing Sentiment Analysis for Offensive Social Media Language
**Notebook:** [tweet_classification.ipynb](https://github.com/Nduka99/AppliedAl/blob/main/tweet_classification.ipynb)

### Overview
[cite_start]This natural language processing challenge involved classifying 13,240 tweets into three categories: Not Offensive (NOT), Targeted Insult (TIN), and Untargeted Insult (UNT)[cite: 22, 23]. [cite_start]The primary hurdle was extreme class imbalance, as the UNT category contained only 524 instances[cite: 24].

### Methodology & Results
* [cite_start]**Preprocessing & Feature Extraction:** Utilized a combination of de-censoring, wordnet lemmatization, and entity-abstraction to restore masked profanity and create a stable vocabulary[cite: 77, 78, 79]. 
* [cite_start]**Matrix Construction:** The most effective approach was a "kitchen-sink" matrix of 278 dimensions, combining TF-IDF, GloVe embeddings, and 28 specifically engineered signals[cite: 96, 94].
* [cite_start]**Two-Stage Pipeline:** Reframed the classification task into a two-stage binary pipeline to isolate the difficult UNT class[cite: 268, 272]. [cite_start]An XGBoost "gatekeeper" first separated NOT tweets from Offensive tweets[cite: 269]. [cite_start]Then, a specialized CatBoost classifier split TIN from UNT using targeted class-weight optimization[cite: 271].
* [cite_start]**Performance:** The final cascade model achieved an accuracy of 0.74 and an F1 Macro of 0.57[cite: 6].
