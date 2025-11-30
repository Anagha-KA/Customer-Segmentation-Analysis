import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from datetime import datetime

class CustomerSegmentation:
    def __init__(self, file_path=None):
        """
        Initializes the segmenter. 
        If file_path is None, we will generate fake data for testing.
        """
        self.file_path = file_path
        self.data = None
        self.rfm = None
        self.model = None

    def load_data(self):
        """
        Loads data from CSV or generates synthetic data if no file is provided.
        """
        if self.file_path:
            print(f"Loading data from {self.file_path}...")
            # Using encoding='ISO-8859-1' to handle special characters
            self.data = pd.read_csv(self.file_path, encoding='ISO-8859-1')
            
            # --- DEBUG: Print columns so we know what we are dealing with ---
            print("Original Columns found:", self.data.columns.tolist())

            # --- FIX: Rename columns to standard names ---
            # This handles the common "Online Retail II" naming differences
            self.data.rename(columns={
                'Price': 'UnitPrice', 
                'Customer ID': 'CustomerID',
                'Invoice': 'InvoiceNo'
            }, inplace=True)
            
            # Basic cleanup
            self.data = self.data.dropna()
            self.data = self.data[self.data['Quantity'] > 0] # Remove returns
            self.data['InvoiceDate'] = pd.to_datetime(self.data['InvoiceDate'])
            
            # Now this line will work because we renamed 'Price' to 'UnitPrice'
            self.data['TotalSum'] = self.data['Quantity'] * self.data['UnitPrice']
        else:
            print("No file provided. Generating SYNTHETIC retail data...")
            self._generate_synthetic_data()
            
        print(f"Data ready. Rows: {self.data.shape[0]}")

    def _generate_synthetic_data(self):
        """
        Internal helper to create fake transaction data for demonstration.
        """
        np.random.seed(42)
        n_rows = 5000
        
        # Create 500 unique customers
        customer_ids = np.random.randint(1000, 1500, n_rows)
        
        # Generate random dates in 2024
        date_range = pd.date_range(start='1/1/2024', end='12/31/2024')
        dates = np.random.choice(date_range, n_rows)
        
        # Generate amounts
        amounts = np.random.uniform(10, 500, n_rows)
        
        self.data = pd.DataFrame({
            'CustomerID': customer_ids,
            'InvoiceDate': dates,
            'TotalSum': amounts,
            'InvoiceNo': [f"INV{i}" for i in range(n_rows)]
        })

    def perform_rfm_analysis(self):
        """
        Transforms raw transactions into RFM (Recency, Frequency, Monetary) matrix.
        """
        print("Calculating RFM metrics...")
        
        # Define the snapshot date as the day after the last transaction
        snapshot_date = self.data['InvoiceDate'].max() + pd.Timedelta(days=1)
        
        # Group by CustomerID
        self.rfm = self.data.groupby(['CustomerID']).agg({
            'InvoiceDate': lambda x: (snapshot_date - x.max()).days, # Recency
            'InvoiceNo': 'count',                                    # Frequency
            'TotalSum': 'sum'                                        # Monetary
        })
        
        # Rename columns for clarity
        self.rfm.rename(columns={
            'InvoiceDate': 'Recency',
            'InvoiceNo': 'Frequency',
            'TotalSum': 'Monetary'
        }, inplace=True)
        
        print(f"RFM Table created for {self.rfm.shape[0]} unique customers.")
        print(self.rfm.head())

    def train_kmeans(self, k=4):
        """
        Scales the data and trains K-Means clustering.
        """
        print(f"Training K-Means with {k} clusters...")
        
        # 1. Normalize the data (K-Means requires this)
        scaler = StandardScaler()
        rfm_scaled = scaler.fit_transform(self.rfm)
        
        # 2. Fit the model
        self.model = KMeans(n_clusters=k, random_state=42)
        clusters = self.model.fit_predict(rfm_scaled)
        
        # 3. Assign clusters back to the dataframe
        self.rfm['Cluster'] = clusters
        
        # Analyze the clusters
        print("\nCluster Analysis (Mean values):")
        print(self.rfm.groupby('Cluster').mean())

    def visualize_3d(self):
        """
        Generates an interactive 3D scatter plot using Plotly.
        """
        print("Generating 3D Visualization...")
        
        # We assume Cluster 0, 1, 2, 3...
        # Let's convert cluster to string so it's treated as a categorical color
        self.rfm['Cluster'] = self.rfm['Cluster'].astype(str)
        
        fig = px.scatter_3d(
            self.rfm, 
            x='Recency', 
            y='Frequency', 
            z='Monetary',
            color='Cluster',
            title='Customer Segments (RFM Analysis)',
            labels={
                'Recency': 'Days Since Last Buy (Recency)', 
                'Frequency': 'Total Orders (Frequency)', 
                'Monetary': 'Total Spent (Monetary)'
            },
            opacity=0.8,
            symbol='Cluster' # Different shapes for different clusters
        )
        
        fig.update_layout(margin=dict(l=0, r=0, b=0, t=40))
        fig.show()

# --- Execution ---
if __name__ == "__main__":
    # 1. Initialize (No file path means we use fake data for now)
    segmenter = CustomerSegmentation('online_retail_II.csv')
    
    # 2. Run Pipeline
    segmenter.load_data()
    segmenter.perform_rfm_analysis()
    segmenter.train_kmeans(k=4) # We are looking for 4 types of customers
    
    # 3. Show the Magic
    segmenter.visualize_3d()