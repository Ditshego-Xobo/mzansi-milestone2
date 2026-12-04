
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, cophenet
from scipy.spatial.distance import pdist


class MzansiSegmenter:
    def __init__(self, X_scaled):
        self.X = X_scaled
        self.optimal_k = None

    def find_optimal_k_elbow(self, k_range=range(2, 11)):
        """Runs K-Means++ and captures inertia."""

        inertias = {}

        # Loop through the specified K values
        for k in k_range:

            # Initialise K-Means using smart initialisation
            model = KMeans(
                n_clusters=k,
                init='k-means++',
                n_init=10,
                random_state=42
            )

            # Fit the model
            model.fit(self.X)

            # Store the inertia for each K
            inertias[k] = model.inertia_

        return inertias


    def validate_with_silhouette(self, k_range=range(2, 11)):
        """Computes silhouette scores to confirm the optimal K."""

        scores = {}

        # Loop through the specified K values
        for k in k_range:

            # Initialise K-Means++
            model = KMeans(
                n_clusters=k,
                init='k-means++',
                n_init=10,
                random_state=42
            )

            # Fit the model and predict cluster labels
            labels = model.fit_predict(self.X)

            # Calculate silhouette score
            scores[k] = silhouette_score(self.X, labels)

        # Identify the K with the highest silhouette score
        self.optimal_k = max(scores, key=scores.get)

        # Display the results
        print("Silhouette scores:", scores)
        print("Optimal K:", self.optimal_k)
        print("Best silhouette score:", scores[self.optimal_k])

        return self.optimal_k


    def build_hierarchical_tree(self, linkage_method='ward'):
        """Builds an agglomerative tree and evaluates cophenetic correlation."""

        # Compute the hierarchical linkage matrix
        linkage_matrix = linkage(
            self.X,
            method=linkage_method
        )

        # Calculate original pairwise Euclidean distances
        original_distances = pdist(
            self.X,
            metric='euclidean'
        )

        # Calculate cophenetic correlation coefficient
        cophenetic_score, cophenetic_distances = cophenet(
            linkage_matrix,
            original_distances
        )

        # Validate linkage matrix shape
        assert linkage_matrix.shape == (
            len(self.X) - 1, 4
        ), "Invalid linkage matrix shape."

        # Display the results
        print("Linkage method:", linkage_method)
        print("Linkage matrix shape:", linkage_matrix.shape)
        print("Cophenetic correlation coefficient:", cophenetic_score)

        return linkage_matrix, cophenetic_score


    def slice_dendrogram(self, n_clusters=None,
                         distance_threshold=None):
        """Extracts flat cluster assignments from the hierarchy."""

        # Validate the clustering parameters
        if n_clusters is None and distance_threshold is None:
            n_clusters = self.optimal_k

        if n_clusters is None and distance_threshold is None:
            raise ValueError("Specify a cluster count or distance threshold.")

        if n_clusters is not None and distance_threshold is not None:
            raise ValueError("Specify only one clustering parameter.")

        # Initialise hierarchical clustering
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            distance_threshold=distance_threshold,
            linkage='ward',
            compute_full_tree=True
        )

        # Fit the model and extract cluster labels
        labels = model.fit_predict(self.X)

        # Validate the output
        assert len(labels) == len(self.X), \
            "Invalid number of cluster labels."

        # Display clustering results
        print("Number of clusters:", len(np.unique(labels)))
        print("Number of customer labels:", len(labels))

        return labels


if __name__ == "__main__":

    # Load the customer dataset
    df = pd.read_csv("mzansi_customers.csv")

    print("Dataset loaded successfully.")
    print("Original dataset shape:", df.shape)

    # Select numerical features
    features = [
        'age',
        'income_zar',
        'stokvel_contribution_zar',
        'mobile_money_txns',
        'avg_txn_value_zar',
        'credit_proxy_score',
        'account_balance_zar',
        'product_holdings'
    ]

    # Handle missing values
    X = df[features].copy()
    X = X.fillna(X.median())

    # Scale the numerical features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Validate preprocessed data
    assert np.isfinite(X_scaled).all()
    assert X_scaled.shape == (len(df), len(features))

    print("\nPreprocessing completed successfully.")
    print("Scaled dataset shape:", X_scaled.shape)

    # Initialise the segmenter
    segmenter = MzansiSegmenter(X_scaled)

    # Run K-Means++ Elbow Method
    print("\n--- Elbow Method ---")
    inertias = segmenter.find_optimal_k_elbow()
    print("Inertia values:", inertias)

    # Validate optimal K using Silhouette analysis
    print("\n--- Silhouette Analysis ---")
    optimal_k = segmenter.validate_with_silhouette()

    # Build the hierarchical tree
    print("\n--- Hierarchical Clustering ---")
    linkage_matrix, cophenetic_score = (
        segmenter.build_hierarchical_tree()
    )

    # Extract flat clusters
    print("\n--- Dendrogram Slicing ---")
    labels = segmenter.slice_dendrogram(
        n_clusters=optimal_k
    )

    # Assign cluster labels to customers
    df['cluster'] = labels

    # Display customer distribution
    print("\nCustomer distribution per cluster:")
    print(df['cluster'].value_counts().sort_index())

    # Final validation
    assert len(inertias) == 9
    assert 2 <= optimal_k <= 10
    assert np.isfinite(cophenetic_score)
    assert -1 <= cophenetic_score <= 1
    assert len(labels) == len(df)
    assert len(np.unique(labels)) == optimal_k
    assert df['cluster'].isnull().sum() == 0

    print("\nAll validation checks passed.")
    print("Phase 2 completed successfully!")
