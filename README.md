# 🛒 Customer Segmentation Engine (K-Means & RFM)

### 📊 Project Overview
In the competitive retail landscape, treating all customers the same leads to wasted marketing budget. This project analyzes transaction data to identify distinct customer segments, allowing businesses to target specific groups (e.g., "Big Spenders" vs. "At-Risk Customers") with personalized strategies.

This is an **Unsupervised Machine Learning** project that uses the **RFM (Recency, Frequency, Monetary)** methodology to transform raw data into behavioral profiles.

### 📷 Project Preview
![Customer Segments 3D Plot](dashboard_screenshot.png)
*(Note: Replace 'dashboard_screenshot.png' with the actual name of the screenshot you uploaded)*

### 🛠️ Tech Stack
* **Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn (K-Means Clustering, StandardScaler)
* **Visualization:** Plotly Express (Interactive 3D Charts)

### 🧠 The Methodology: RFM Analysis
We transformed the raw transaction data into three key metrics for every customer:
1.  **Recency:** How many days since their last purchase?
2.  **Frequency:** How many times have they purchased?
3.  **Monetary:** How much total money have they spent?

### 🔍 Key Findings (The Clusters)
The K-Means algorithm identified 4 distinct customer personas:
* **Cluster 0 (The Whales):** High spending, frequent buyers. **Action:** Assign account managers / VIP rewards.
* **Cluster 1 (Loyal Customers):** Regular buyers with average spending. **Action:** Upsell campaigns.
* **Cluster 2 (At-Risk):** Haven't purchased in a long time (High Recency). **Action:** Win-back coupons.
* **Cluster 3 (New/Low-Value):** Recent first purchase or low spending. **Action:** Welcome emails.

### 🚀 How to Run
1.  **Clone the repo:**
    ```bash
    git clone [https://github.com/YOUR_USERNAME/Customer-Segmentation-Analysis.git](https://github.com/YOUR_USERNAME/Customer-Segmentation-Analysis.git)
    ```
2.  **Install dependencies:**
    ```bash
    pip install pandas numpy scikit-learn plotly
    ```
3.  **Run the analysis:**
    ```bash
    python customer_segmentation.py
    ```
    *The script will generate a synthetic dataset automatically if no CSV is provided, or load 'online_retail_II.csv' if present.*

---
*Created by [Your Name]*