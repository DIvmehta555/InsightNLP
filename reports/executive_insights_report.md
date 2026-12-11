# InsightNLP Executive Analysis Report

## 1. Dataset Overview
- **Total Reviews Analyzed:** 394,662
- **Unique Products:** 67,694
- **Mean Star Rating:** 4.179
- **Median Review Length:** 57.0 words

## 2. Key Statistical Insights
- Analyzed 394,662 reviews across 67,694 products: 77.94% Positive (95% CI: 77.81%–78.07%), 14.51% Negative (95% CI: 14.4%–14.62%), and 7.55% Neutral.
- 'Product Quality & Taste' is the #1 driver of negative aspect mentions (4,178 negative mentions, 25.1% of all negative aspect feedback; 12.99% negative rate within mentions).
- 'Customer Service' has the highest dissatisfaction rate at 24.74% negative across 3,901 mentions.
- Core strength: 'Delivery & Shipping' achieves 80.17% positive sentiment across 7,349 mentions.
- Topic modeling identifies 'Snacks & Taste' as the largest complaint cluster (3,188 negative reviews, 19.77% negative).
- Trend anomaly detected: 1 month(s) showed elevated negative feedback (peak: 2006-02 at 22.45% negative, z = 2.98).
- Review behavior: Negative reviews have a median length of 63.0 words vs 54.0 words for positive reviews (Mann-Whitney U, p = 0.00e+00, statistically significant).

## 3. Actionable Business Recommendations
- [Product Quality & Taste — 25.1% of negative aspect mentions] Conduct batch-level quality assurance checks on top-complained SKUs, tighten freshness/expiration controls, and review supplier consistency.
- [Packaging & Condition — 25.0% of negative aspect mentions] Upgrade protective inner packaging, tamper seals, and crush-resistant boxing for fragile or liquid items to cut transit damage.
- [Usability & Performance — 20.1% of negative aspect mentions] Improve usage/preparation instructions on product listings and packaging to reduce customer friction and misuse complaints.

## 4. Aspect-Based Sentiment Breakdown

| Aspect | Mentions | Positive | Neutral | Negative | Positive_Pct | Negative_Pct |
| --- | --- | --- | --- | --- | --- | --- |
| Product Quality & Taste | 32157 | 24957 | 3022 | 4178 | 77.61 | 12.99 |
| Packaging & Condition | 21740 | 15206 | 2372 | 4162 | 69.94 | 19.14 |
| Usability & Performance | 17533 | 12653 | 1527 | 3353 | 72.17 | 19.12 |
| Price & Value | 15729 | 11374 | 1485 | 2870 | 72.31 | 18.25 |
| Delivery & Shipping | 7349 | 5892 | 339 | 1118 | 80.17 | 15.21 |
| Customer Service | 3901 | 2684 | 252 | 965 | 68.8 | 24.74 |

## 5. Discovered Topics

| topic_id | label | keywords | top_keywords_str | doc_count | doc_share_pct |
| --- | --- | --- | --- | --- | --- |
| 0 | Snacks & Taste | ['not', 'taste', 'flavor', 'it', 'can', 'water', 'sweet', 'little', 'sugar', 'don'] | not, taste, flavor, it, can, water, sweet, little | 16130 | 32.26 |
| 1 | Coffee & Beverages | ['tea', 'green', 'green tea', 'teas', 'tea tea', 'drink', 'flavor', 'iced', 'cup', 'bags'] | tea, green, green tea, teas, tea tea, drink, flavor, iced | 3859 | 7.72 |
| 2 | Coffee & Beverages (2) | ['coffee', 'cup', 'cup coffee', 'cups', 'roast', 'strong', 'flavor', 'bold', 'coffee coffee', 'keurig'] | coffee, cup, cup coffee, cups, roast, strong, flavor, bold | 4618 | 9.24 |
| 3 | Pet Food & Treats | ['dog', 'dogs', 'treats', 'loves', 'treat', 'dog food', 'dog loves', 'food', 'chew', 'teeth'] | dog, dogs, treats, loves, treat, dog food, dog loves, food | 3126 | 6.25 |
| 4 | Snacks & Taste (2) | ['chocolate', 'dark', 'dark chocolate', 'bar', 'bars', 'cookies', 'milk', 'peanut', 'butter', 'peanut butter'] | chocolate, dark, dark chocolate, bar, bars, cookies, milk, peanut | 3359 | 6.72 |
| 5 | Topic 6: Free, Gluten, Gluten Free | ['free', 'gluten', 'gluten free', 'bread', 'mix', 'cookies', 'flour', 'pasta', 'sugar', 'sugar free'] | free, gluten, gluten free, bread, mix, cookies, flour, pasta | 2503 | 5.01 |
| 6 | Pricing & Value | ['price', 'best', 'store', 'ever', 'can', 'grocery', 'local', 've', 'shipping', 'stores'] | price, best, store, ever, can, grocery, local, ve | 13122 | 26.24 |
| 7 | Pet Food & Treats (2) | ['food', 'cat', 'cats', 'cat food', 'eat', 'dry', 'dog food', 'foods', 'baby', 'canned'] | food, cat, cats, cat food, eat, dry, dog food, foods | 3282 | 6.56 |

## 6. Sentiment Model Evaluation

| Model | Accuracy | Macro_Precision | Macro_Recall | Macro_F1 | Weighted_F1 | Train_Time_s | Infer_Time_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Multinomial Naive Bayes | 0.8663 | 0.7355 | 0.5912 | 0.6274 | 0.8455 | 79.02 | 0.033 |
| Logistic Regression | 0.8528 | 0.6826 | 0.7601 | 0.7083 | 0.8681 | 98.31 | 0.048 |
| Linear SVM | 0.8803 | 0.7087 | 0.7361 | 0.7213 | 0.8841 | 121.06 | 0.125 |
