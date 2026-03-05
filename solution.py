import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

#1. Load dataset with pandas 
df = pd.read_csv("Mall_Customers.csv")

# Preview
print(df.head())
print("_________")
print(df.info())

#2. Select numeric features
X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]
print(X.head())
print("_________________")
#3. Handle missing values (drop or fill) 
X= X.dropna()
print(X.isnull().sum())
#4. Scale with StandardScaler 
X_scaled = StandardScaler().fit_transform(X)

K = range(2, 11)

# 5. Try K-Means with k = 2..10 
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    cluster=kmeans.fit_predict(X_scaled)
    plt.scatter(X_scaled[:,1],X_scaled[:,2], c=cluster)
    plt.scatter(kmeans.cluster_centers_[:,1], kmeans.cluster_centers_[:,2], marker="X", s=200)
    plt.show()
 

inertias=[]
scores=[]
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels=kmeans.fit_predict(X_scaled)
    inertias.append(kmeans.inertia_)
    scores.append(silhouette_score(X_scaled, labels))

# 6. Plot elbow + silhouette 
plt.plot(list(K),inertias, marker="o")
plt.xlabel("K")
plt.ylabel("Inertia")
plt.show()

plt.plot(list(K),scores, marker="o")
plt.xlabel("K")
plt.ylabel("silhouette_score")
plt.show()
print("_________________")

# 7. Choose best k and justify(Read Analysis.txt file)
best_k = K[np.argmax(scores)]

print("Best k based on silhouette:", best_k)


kmeans = KMeans(n_clusters=best_k, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

 
plt.scatter(X_scaled[:,1], X_scaled[:,2], c=clusters)
plt.scatter(kmeans.cluster_centers_[:,1],
            kmeans.cluster_centers_[:,2],
            marker="X",
            s=200,
            c="red")

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segments")
plt.show()

