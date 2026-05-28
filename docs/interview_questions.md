# Interview Questions and Answers

## 1. What type of recommendation system did you build?

I built a content-based recommendation system. It recommends products by comparing product features such as category, brand, color, fabric, usage, season, price, rating, reviews, and description.

## 2. Why did you use cosine similarity?

Cosine similarity is useful for comparing product vectors. It measures how similar two products are based on the direction of their vectors, which works well when text and categorical features are converted into numeric vectors.

## 3. What is TF-IDF?

TF-IDF stands for Term Frequency-Inverse Document Frequency. It converts product text into numbers and gives more importance to meaningful words that help distinguish one product from another.

## 4. Why did you use one-hot encoding?

Machine learning models cannot directly understand text categories like `Footwear` or `Cotton`. One-hot encoding converts each category into numeric columns so the model can use them.

## 5. Why did you scale numeric features?

Features like price and reviews can have larger values than ratings or discounts. Scaling keeps numeric features balanced so one large-value column does not dominate the similarity score.

## 6. Is this a supervised or unsupervised project?

It is unsupervised because there is no target label such as purchased or not purchased. The system finds similar products based on product features.

## 7. How did you handle missing values?

Text missing values are filled with `unknown`. Numeric missing values are converted safely and filled with the median value of each column.

## 8. What are the main limitations?

The main limitations are small dataset size, no real user behavior data, no product images, and no purchase history. Because of that, the system can recommend similar products but cannot fully learn personal user preferences.

## 9. How would you improve this project?

I would add user click and purchase data, build a hybrid recommender, include product image embeddings, add more filters, and evaluate recommendations using click-through rate or conversion rate.

## 10. How do you explain the recommendation flow?

The app loads the catalog, cleans the data, creates product features, converts features into vectors, calculates cosine similarity between products, and returns the top products most similar to the selected item.
