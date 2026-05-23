# Recommendation System — End-to-End Implementation

A complete recommendation system built from scratch covering retrieval, ranking, and bias correction.
Built for learning and interview preparation.

---

## Project Structure

```
zz/
├── pipeline.py              ← Run this to see the full system end-to-end
├── requirements.txt
│
├── data/
│   └── generate.py          ← Creates synthetic users, items, interactions
│
├── two_tower/
│   ├── dataset.py           ← PyTorch Dataset for interaction data
│   ├── model.py             ← Two-tower neural network
│   ├── train.py             ← Training loop
│   └── retrieval.py         ← FAISS index + nearest neighbor search
│
├── ranking/
│   ├── metrics.py           ← NDCG, MAP, MRR implementations
│   └── ltr.py               ← LightGBM LambdaRank
│
└── bias/
    └── ips.py               ← Inverse Propensity Scoring
```

---

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python pipeline.py
```

---

## The 3-Stage Architecture

Every production recommendation system has 3 stages. You cannot run a heavy model on millions of items in real-time, so you narrow down progressively:

```
All Items (2,000 in our system / millions in production)
         │
         ▼
┌─────────────────────┐
│   STAGE 1: RETRIEVAL │   ← Fast, rough, handles millions of items
│   Two-Tower + FAISS  │     Returns ~20 candidates in milliseconds
└─────────────────────┘
         │
         ▼
┌─────────────────────┐
│   STAGE 2: RANKING   │   ← Slow, precise, only sees ~20 candidates
│   LightGBM LambdaRank│     Uses all available features
└─────────────────────┘
         │
         ▼
┌─────────────────────┐
│  STAGE 3: BIAS FIX  │   ← Correct for position/popularity bias
│  IPS Reweighting    │     Applied during training, not serving
└─────────────────────┘
         │
         ▼
Final Top-5 shown to user
```

---

## Stage 1: Two-Tower Model + FAISS

### The Core Problem: How to Represent Users and Items

A user cannot be fed directly into a neural network as a string like "User_142".
The solution is **embeddings** — representing everything as a list of numbers (a vector).

```
user_id=142  →  [0.21, -0.54, 0.87, 0.33, ...]   ← 32 numbers
item_id=87   →  [0.22, -0.51, 0.85, 0.31, ...]   ← 32 numbers
```

If a user likes an item, their vectors should point in the same direction (be "close").
Similarity is measured with **dot product**:

```
user_vec · item_vec = high number → good match
user_vec · item_vec = low number  → bad match
```

### What is a Two-Tower Model?

It is a neural network with two separate sub-networks called "towers":

```
User Side                        Item Side
─────────────────────────────────────────────────────────
user_id, age_bucket,             item_id, genre,
gender, country                  popularity
      │                                │
 [User Tower]                    [Item Tower]
 nn.Embedding(5000, 32)          nn.Embedding(2000, 32)
 nn.Linear(35, 64)               nn.Linear(34, 64)
 nn.ReLU()                       nn.ReLU()
 nn.Linear(64, 32)               nn.Linear(64, 32)
 F.normalize()                   F.normalize()
      │                                │
 user_embedding                  item_embedding
 shape: (batch, 32)              shape: (batch, 32)
      └──────────────┬───────────────┘
                     │
               dot product
                     │
              similarity score
              (scalar per pair)
```

Both towers are trained together so that the embeddings become meaningful.

### What is Contrastive Learning?

During training, the model sees:
- **Positive pair**: User watched this movie → push their vectors closer
- **Negative pair**: User did not watch that movie → push vectors apart

The MSE loss between predicted score and actual rating achieves this implicitly.

### Why F.normalize?

Normalizing the output vectors to unit length (magnitude = 1) means:

```
dot product = cosine similarity  (when both vectors have length 1)
```

Cosine similarity is bounded between -1 and +1, which makes training stable.

### What is an Embedding Layer?

`nn.Embedding(5000, 32)` is just a lookup table:

```
Row 0:    [ 0.21, -0.54, 0.87, ... ]   ← embedding for user_id=0
Row 1:    [-0.13,  0.92, 0.11, ... ]   ← embedding for user_id=1
...
Row 4999: [ 0.09,  0.78, -0.33, ... ]  ← embedding for user_id=4999
```

The model learns these numbers during training. They start random and become meaningful.

### PyTorch Training Loop

```
For each batch of (user_id, item_id, rating):
  1. optimizer.zero_grad()  ← clear gradients from previous batch
  2. score = model(user_id, item_id)  ← forward pass
  3. loss = MSE(score, rating/5.0)    ← how wrong are we?
  4. loss.backward()        ← compute gradients (backpropagation)
  5. optimizer.step()       ← adjust weights to reduce loss
```

Why `rating / 5.0`? The model outputs values in [-1, 1] range. Ratings are 1-5.
Dividing by 5 normalizes ratings to [0.2, 1.0], a comparable range.

Why `zero_grad()`? PyTorch accumulates gradients by default. Without clearing them,
gradients from the previous batch add onto the current batch's gradients, corrupting training.

### What is a Batch?

Training on 200,000 rows at once would require too much memory.
Instead, the data is split into small chunks called **batches** (e.g., 1024 rows).

```
200,000 interactions ÷ 1024 = ~195 batches per epoch
```

One pass through all batches = 1 epoch. After 5 epochs, the model has seen each
interaction 5 times, learning more with each pass.

**Shuffle** randomizes the order of batches each epoch so the model doesn't
overfit to the order of the data.

### FAISS: Finding Similar Items Fast

After training, each item has an embedding vector. At serving time you need:

> "Given user_142's embedding, find the 20 most similar item embeddings"

**Naive approach**: compare against all 2000 items one by one.
Works for 2000 items. Fails for 10 million items.

**FAISS approach**: organizes vectors into clusters at index-build time.
At query time, only searches relevant clusters. Returns approximate nearest
neighbors in milliseconds even at 1 billion items.

```
BUILD (offline, done once):
  Compute all item embeddings
  Load them into FAISS index

QUERY (online, per user request):
  Compute user embedding
  faiss_index.search(user_embedding, top_k=20)
  Returns 20 nearest item_ids and their scores
```

`IndexFlatIP` = exact search using Inner Product (dot product).
For production at scale, use `IndexIVFFlat` or `IndexHNSW` for approximate but faster search.

---

## Stage 2: Learning to Rank (LTR)

### Why Ranking After Retrieval?

FAISS returns 20 candidates using only embedding similarity.
It ignores features like: user's recent activity, item freshness, time of day,
device type, current trending items.

The ranking model sees all these features and re-scores the 20 candidates precisely.

### What is LambdaRank?

LambdaRank is an algorithm that directly optimizes NDCG (see metrics below).
It is implemented in LightGBM with `objective="lambdarank"`.

Unlike regular regression, LambdaRank:
- Compares items **within the same user's list** (not across users)
- Assigns gradient weights based on how much swapping two items would change NDCG
- Focuses training on the most impactful ranking improvements

### Group Sizes

LightGBM needs to know which rows belong to the same user so it can
rank items within each user's list:

```python
# Wrong input to LightGBM:
groups = [142, 142, 142, 55, 55, 55, ...]   ← user IDs

# Correct input to LightGBM:
groups = [3, 3, ...]   ← count of items per user (user 142 has 3, user 55 has 3)
```

### Feature Importance

LightGBM computes which features contributed most to ranking decisions.

In our system, `avg_rating` dominated by 170x — meaning the model found a shortcut:
"just recommend globally high-rated items to everyone." This is a bias.

A well-trained system on real data would show more balanced feature importance,
with user-specific features like watch history having high importance.

---

## Evaluation Metrics

These three metrics measure how good your ranked list is.
They are almost always asked in recommendation system interviews.

### Setup: What Do They Measure?

Given a ranked list of 5 items, and knowing which ones are truly relevant:

```
Position 1: item_186   ✓  (relevant, rating=5)
Position 2: item_1812  ✗  (not relevant)
Position 3: item_651   ✓  (relevant, rating=4)
Position 4: item_1211  ✗  (not relevant)
Position 5: item_1858  ✗  (not relevant)
```

### MRR — Mean Reciprocal Rank

> "How high is the FIRST relevant item?"

```
First relevant item is at position 1
MRR = 1 / 1 = 1.0

If first relevant was at position 3:
MRR = 1 / 3 = 0.33
```

**Use when**: you only show 1 result (voice assistants, search boxes).
**Weakness**: ignores everything after the first hit.

### MAP — Mean Average Precision

> "Are ALL relevant items ranked high?"

```
Position 1: ✓ → precision = 1/1 = 1.00
Position 2: ✗
Position 3: ✓ → precision = 2/3 = 0.67

Average Precision = (1.00 + 0.67) / 2 = 0.83
```

Only averages precision at positions where relevant items appear.
**Use when**: binary relevance (relevant / not relevant).

### NDCG — Normalized Discounted Cumulative Gain

> "Are highly RATED items at the TOP? Position matters more at the top."

```
DCG  = Σ  relevance[i] / log2(position[i] + 1)
IDCG = DCG of the perfect ranking
NDCG = DCG / IDCG
```

Position 1 is worth 1/log2(2)=1.0x. Position 3 is worth 1/log2(4)=0.5x.
A relevant item at position 1 counts twice as much as at position 3.

NDCG ranges from 0 (worst) to 1.0 (perfect).

**Use when**: graded relevance (ratings 1-5, not just binary).
**This is the standard metric for recommendation systems.**

### When to Use Which

| Scenario | Metric |
|---|---|
| Search engine, 1 result shown | MRR |
| News feed, all relevant items matter equally | MAP |
| Movie recommendations with ratings | NDCG |
| E-commerce product ranking | NDCG |

---

## Stage 3: Bias Correction (IPS)

### What is Position Bias?

Users can only click what they see. Items shown at position 1 get far more
clicks than items at position 9, regardless of quality.

```
Position 1: 60% click rate  ← impossible to miss
Position 9: 5% click rate   ← user had to scroll
```

If you train on raw clicks, the model learns:
> "Items at position 1 are great" — but that's just because they were shown there.

### What is IPS?

Inverse Propensity Scoring corrects this by **reweighting** each training sample.

**Propensity** = P(item was seen | position)

```
IPS weight = 1 / propensity

position 1: weight = 1/0.60 = 1.67   ← seen often, low weight
position 9: weight = 1/0.05 = 20.0   ← rarely seen, high weight
```

A click at position 9 is much more informative — the user really wanted that item.
So that sample counts 12x more in training than a click at position 1.

### Clipped IPS

If propensity is very small (e.g., 0.01), the IPS weight becomes 100.
One rare interaction would dominate the entire training loss.

**Clipped IPS**: cap the maximum weight at a value like 10.

```python
ips_weight = min(1/propensity, 10.0)
```

This prevents training instability while still correcting most of the bias.

### How to Apply in Training

```python
# LightGBM
lgb.Dataset(X, label=y, weight=ips_weights)

# PyTorch
loss = nn.MSELoss(reduction='none')(predictions, targets)
loss = (loss * ips_weights).mean()
```

---

## The Data

### users.csv
| Column | Description |
|---|---|
| user_id | Unique user identifier (0–4999) |
| age_bucket | Age group: 0=teen, 1=20s, 2=30s, 3=40s, 4=50+ |
| gender | 0 or 1 |
| country | 0–49 (50 countries) |

### items.csv
| Column | Description |
|---|---|
| item_id | Unique item identifier (0–1999) |
| genre | 0–19 (20 genres) |
| popularity | Exponentially distributed (most items have low popularity) |
| avg_rating | Average rating this item receives (2.5–5.0) |

### interactions.csv
| Column | Description |
|---|---|
| user_id | Which user interacted |
| item_id | Which item they interacted with |
| rating | Rating given (1.0–5.0) |
| position | Where on screen the item was shown (1=top, 10=bottom) |
| timestamp | Order of events (used for train/test split) |

**Why exponential distribution for popularity?**
In real life, a few items get 90% of all clicks (Netflix top 10, Amazon bestsellers).
Most items are barely seen. Exponential distribution captures this "long tail."

**Why position in interactions?**
Position is needed to estimate propensity for IPS.
It also exposes position bias — items at position 1 appear more often in interactions
even though that does not mean they are better.

---

## Interview Cheat Sheet

### "Why two-tower over a single model?"

Single model: concat user+item features → one big network.
Problem: at serving time you'd need to run this for every (user, item) pair.
At 10M items, that's 10M forward passes per user request — too slow.

Two-tower: item embeddings are pre-computed offline and indexed in FAISS.
At serving time, only one forward pass (the user tower) + one FAISS search.

### "How do you handle a new user with no history?" (Cold Start)

For users: use demographic features (age, country) instead of user_id embedding.
For items: use content features (genre, description embeddings) instead of item_id embedding.
Also: show popular items, ask onboarding questions, use exploration strategies.

### "Your model only recommends the same 50 items to everyone. Why?"

This is popularity bias. Popular items appear so often in training data that
the model learns to recommend them universally. Fixes:
- IPS to downweight popular items
- Hard negative mining (force model to see unpopular items)
- Popularity-aware loss functions
- Ensuring retrieval diversity constraints

### "What metric would you use to evaluate your recommendation system?"

Offline: NDCG@K (ranking quality with graded relevance), MAP@K, MRR@K.
Online: Click-through rate (CTR), conversion rate, session length, revenue.
Always pair offline and online metrics — offline NDCG does not always correlate
with online CTR due to feedback loops, novelty effects, and presentation bias.

### "Explain the difference between retrieval and ranking."

Retrieval: fast, approximate, handles millions of items.
Uses simple models (two-tower dot product) and ANN search (FAISS).
Goal: find a small set of candidates (20-1000) that are probably relevant.

Ranking: slow, precise, handles only the retrieved candidates.
Uses complex models (LightGBM, DNNs) with many features.
Goal: find the best ordering of candidates to maximize user engagement.

### "What is NDCG and why do you use it over accuracy?"

NDCG measures ranking quality, not classification accuracy.
A recommendation system's job is to put the BEST items at the TOP,
not just to label items as relevant/irrelevant.

NDCG handles this through position discounting:
an item at rank 1 contributes more than the same item at rank 5.
It also handles graded relevance (rating=5 is better than rating=3).

Accuracy treats all correct predictions equally regardless of position —
useless for evaluating ranked lists.

### "How would you scale this to 100M users and 10M items?"

- Replace IndexFlatIP with IndexIVFFlat or HNSW (approximate, much faster)
- Shard the FAISS index across multiple machines
- Pre-compute item embeddings nightly (not per request)
- Cache user embeddings for active users
- Use Spark for feature pipeline (instead of in-memory pandas)
- Serve model with TorchServe or Triton inference server
- Use Airflow to schedule nightly training and embedding refresh
