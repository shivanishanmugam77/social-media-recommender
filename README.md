# Machine Learning for Content Recommendations in Social Media

Companion notebook for the presentation *Implementation of Machine Learning for Content Recommendations in Social Media* (ICCB-AI 2025) by Shivani S and Anirudh Srinivas.

MovieLens 100K (943 users, 1,682 items, 100,000 ratings) is used as a stand-in for social-media interaction data. The dataset downloads automatically.

## What's implemented
- Popularity baseline
- Content-based filtering (TF-IDF weighted genre vectors)
- Collaborative filtering: item-based and user-based (cosine similarity, 50 neighbours)
- Matrix factorization (SVD, latent factors tuned by RMSE)
- Neural Collaborative Filtering in PyTorch (implicit feedback with negative sampling)
- Hybrid recommender
- Evaluation: RMSE, Precision@10, Recall@10, NDCG@10, coverage, diversity
- Key challenges: cold start, sparsity (93.7% of the matrix is empty), filter bubble / echo chamber, and ethical notes

## Results (80/20 per-user split, K = 10)
| Model | RMSE | Precision@10 | Recall@10 | NDCG@10 | Coverage | Diversity |
|---|---|---|---|---|---|---|
| Popularity | n/a | 0.1315 | 0.1217 | 0.1737 | 0.0315 | 0.6713 |
| Content-Based | n/a | 0.0422 | 0.0370 | 0.0552 | 0.2771 | 0.1168 |
| Item-CF | 0.9947 | 0.1804 | 0.1665 | 0.2379 | 0.4174 | 0.7023 |
| User-CF | 0.9684 | **0.2163** | **0.2271** | **0.2957** | 0.1284 | 0.7053 |
| SVD | 0.9846 | 0.1700 | 0.1504 | 0.2233 | 0.1593 | 0.6817 |
| Deep Learning (NCF) | n/a | 0.1412 | 0.1338 | 0.1818 | 0.0517 | **0.7364** |
| Hybrid | **0.9517** | 0.2072 | 0.2065 | 0.2826 | 0.2325 | 0.6228 |

**Takeaways**
- User-based CF ranks best on Precision, Recall and NDCG; the hybrid is a close second and has the lowest rating-prediction error (RMSE).
- The hybrid gives noticeably better coverage than User-CF (0.23 vs 0.13) and, in the cold-start comparison (Popularity, Content-Based, Item-CF, SVD, Hybrid), scores highest for users with fewer than 25 training ratings (Recall@10 0.257 vs 0.181 for Item-CF).
- Content-based filtering using genres alone is weak, since genre is a coarse signal.
- Item-CF has the widest catalogue coverage (0.42).

## Run it
```bash
pip install -r requirements.txt
jupyter notebook social_media_recommender.ipynb
```
Or open the notebook in Google Colab and choose **Run all**. A GPU is not required.
