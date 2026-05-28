# Fashion Product Recommendation System

A complete beginner-friendly machine learning project that recommends similar fashion products for an e-commerce catalog. The project uses Python, Pandas, NumPy, Scikit-learn, cosine similarity, feature engineering, exploratory data analysis, Plotly visualizations, and a Streamlit user interface.

This project is designed to be simple enough for a 2nd-year CSE student and polished enough for Data Science internship applications.

## Project Structure

```text
fashion-recommendation-system/
|
|-- data/
|   |-- fashion_products.csv
|-- notebooks/
|   |-- 01_eda_and_recommendations.ipynb
|-- src/
|   |-- __init__.py
|   |-- data_preprocessing.py
|   |-- eda.py
|   |-- recommender.py
|-- docs/
|   |-- career_materials.md
|   |-- interview_questions.md
|-- screenshots/
|   |-- README.md
|-- app.py
|-- requirements.txt
|-- README.md
```

## Dataset

The dataset is a realistic fashion and e-commerce product catalog with 36 products. Each row represents one product sold by an online fashion store.

Important columns:

- `product_id`: Unique product code.
- `product_name`: Product name shown to customers.
- `brand`: Fashion brand.
- `category`: Clothing, Footwear, or Accessories.
- `sub_category`: Product type such as Shirts, Dresses, Sneakers, Bags, Watches.
- `gender`: Men, Women, or Unisex.
- `color`, `fabric`, `season`, `usage`: Style and shopping attributes.
- `price`, `discount_percent`, `rating`, `reviews`: Numeric e-commerce signals.
- `description`: Short product description used for text similarity.

## Preprocessing

The preprocessing code is in `src/data_preprocessing.py`.

Steps performed:

1. Load the CSV file using Pandas.
2. Standardize column names.
3. Remove duplicate rows and duplicate product IDs.
4. Fill missing text values with `unknown`.
5. Convert numeric columns safely using `pd.to_numeric`.
6. Fill missing numeric values with the median.
7. Clip unrealistic values such as ratings outside 1 to 5.
8. Reset the index after cleaning.

## Feature Engineering

New features are created to improve recommendations:

- `discounted_price`: Final customer price after discount.
- `review_log`: Log-transformed review count to reduce the effect of very popular products.
- `popularity_score`: Simple score combining rating and review activity.
- `combined_text`: Text feature combining product name, category, brand, color, fabric, usage, season, and description.

These features help the model understand both product style and business signals.

## Model Logic

This is a content-based recommendation system. It recommends products similar to the product selected by the user.

The model uses:

- `TfidfVectorizer` for product text and descriptions.
- `OneHotEncoder` for categorical values like brand, category, fabric, color, season, and usage.
- `StandardScaler` for numeric values like price, rating, discount, reviews, and popularity score.
- `cosine_similarity` to compare all product vectors.

## Cosine Similarity Explained Simply

Cosine similarity measures how close two products are based on their feature vectors.

Think of each product as a point in a high-dimensional space. If two products have similar words, similar category, similar price range, similar usage, and similar ratings, their vectors point in a similar direction.

Cosine similarity ranges from 0 to 1 in this project:

- `1.0` means very similar.
- `0.5` means somewhat similar.
- `0.0` means not similar.

## Recommendation Flow

1. User opens the Streamlit app.
2. User selects a product from the dropdown.
3. The app finds that product in the cleaned catalog.
4. The trained recommender checks the similarity score between the selected product and every other product.
5. The selected product itself is removed from the result.
6. The top 5 or more most similar products are displayed.

## Exploratory Data Analysis

The Streamlit app includes EDA charts:

- Product count by category.
- Catalog split by usage occasion.
- Price distribution by category.
- Rating vs price with review volume.

These visualizations help understand product mix, customer ratings, pricing, and catalog diversity.

## Accuracy and Performance Discussion

Traditional accuracy is not the best metric here because this is an unsupervised content-based recommender. There are no user click labels or purchase labels in the dataset.

Instead, the project reports practical recommender metrics:

- `Average Top-5 Similarity`: Measures how similar the returned recommendations are to the selected item.
- `Response Time`: Measures how fast recommendations are generated.
- `Catalog Size`: Shows the number of products available for recommendation.

For a real production system, better evaluation would use click-through rate, add-to-cart rate, conversion rate, user ratings, and A/B testing.

## Challenges

- Fashion products depend on personal taste, which is hard to capture without user behavior data.
- A small dataset limits recommendation variety.
- Similarity can be affected if descriptions are too short or inconsistent.
- New users and new products create a cold-start problem.
- Price and popularity need scaling so they do not dominate text and category features.

## Future Improvements

- Add user behavior data such as clicks, wishlists, carts, and purchases.
- Build a hybrid recommender using both content-based and collaborative filtering.
- Use product images with computer vision embeddings.
- Add filters for budget, gender, brand, size, and occasion.
- Store catalog data in a database.
- Deploy the app on Streamlit Community Cloud.
- Add automated tests for preprocessing and recommendation quality.

## Setup Instructions

1. Clone or download this project.

```bash
git clone <your-repository-url>
cd fashion-recommendation-system
```

2. Create a virtual environment.

```bash
python -m venv .venv
```

3. Activate the virtual environment.

Windows:

```bash
.venv\Scripts\activate
```

macOS or Linux:

```bash
source .venv/bin/activate
```

4. Install dependencies.

```bash
pip install -r requirements.txt
```

5. Run the Streamlit app.

```bash
streamlit run app.py
```

6. Open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## Example Recommendation Output

If the user selects `Minimal White Sneakers`, the app returns at least 5 similar products. Example outputs may include:

- Performance Running Shoes
- Trail Hiking Shoes
- Platform Sandals
- Leather Office Loafers
- Ankle Length Boots

The exact order depends on text, category, style attributes, price, rating, and review similarity.

## GitHub Project Description

Content-based Fashion Product Recommendation System built with Python, Pandas, NumPy, Scikit-learn, cosine similarity, Plotly, and Streamlit. Includes data cleaning, feature engineering, EDA, recommendation engine, performance discussion, and beginner-friendly documentation.

## Resume Bullet Points

- Built a content-based fashion product recommendation system using Python, Pandas, NumPy, Scikit-learn, and cosine similarity to suggest similar products from an e-commerce catalog.
- Performed data cleaning, preprocessing, feature engineering, TF-IDF text vectorization, one-hot encoding, and numeric scaling for product similarity modeling.
- Developed an interactive Streamlit dashboard with product selection, top-N recommendations, similarity scores, EDA charts, and recommender performance metrics.
- Documented model logic, cosine similarity, recommendation flow, challenges, future improvements, and setup instructions for a GitHub-ready data science portfolio project.

## LinkedIn Post

I built a beginner-friendly Fashion Product Recommendation System using Python, Pandas, NumPy, Scikit-learn, cosine similarity, Plotly, and Streamlit.

The project recommends similar fashion products from an e-commerce catalog using product descriptions, category, brand, color, fabric, season, usage, price, ratings, discounts, and review activity.

What I implemented:

- Cleaned and preprocessed a realistic fashion product dataset
- Engineered product features such as discounted price and popularity score
- Used TF-IDF, one-hot encoding, scaling, and cosine similarity
- Built a Streamlit UI for selecting a product and viewing recommendations
- Added EDA charts and performance discussion

This project helped me understand how recommendation systems work in real e-commerce platforms and how machine learning concepts can be explained simply.

## Beginner ML Concepts Used

- Data cleaning: Making raw data consistent and usable.
- Feature engineering: Creating better inputs for the model.
- TF-IDF: Giving importance to meaningful words in product text.
- One-hot encoding: Converting categories into numbers.
- Scaling: Keeping numeric columns on a similar range.
- Cosine similarity: Finding products that are close to each other.
- Content-based filtering: Recommending items based on item features.

## Files to Explore First

- `app.py`: Streamlit app.
- `src/data_preprocessing.py`: Dataset cleaning and feature engineering.
- `src/recommender.py`: Cosine similarity recommendation engine.
- `src/eda.py`: Plotly visualizations.
- `notebooks/01_eda_and_recommendations.ipynb`: Notebook walkthrough.
