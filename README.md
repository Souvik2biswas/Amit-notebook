# Grow Tech AI Program – Study Notes

*Organized from notebook photos, expanded with comprehensive technical depth, mathematical formulas, code examples, architectural concepts, and practical insights.*

---

## 📋 Table of Contents

- [1. NLP Fundamentals](#1-nlp-fundamentals)
- [2. Text Preprocessing](#2-text-preprocessing)
- [3. Machine Learning Basics](#3-machine-learning-basics)
- [4. Decision Trees](#4-decision-trees)
- [5. Neural Networks & Deep Learning](#5-neural-networks--deep-learning)
- [6. Word Embeddings, Transformers & BERT](#6-word-embeddings-transformers--bert)
- [7. LLMs & Vector Databases](#7-llms--vector-databases)
- [8. Databases & Authentication Basics](#8-databases--authentication-basics)
- [9. System Design: Load Balancing & Auto Scaling](#9-system-design-load-balancing--auto-scaling)
- [10. AWS Hands-On: Hosting a Website](#10-aws-hands-on-hosting-a-website)
- [11. Networking: IP Addressing & Subnetting](#11-networking-ip-addressing--subnetting)
- [12. Python Fundamentals](#12-python-fundamentals)
- [13. Claude & AI Developer Tools](#13-claude--ai-developer-tools)
- [14. Other Notes — Newborn Care & Nursing Basics](#14-other-notes--newborn-care--nursing-basics)

---

## 1. NLP Fundamentals

**What is NLP?**
Natural Language Processing (NLP) is an interdisciplinary subfield of artificial intelligence, computer science, and linguistics. It focuses on enabling computers to process, interpret, extract meaning from, and generate human (natural) language in text and speech formats. 

Computers natively operate on binary code and numerical data, whereas natural language is inherently high-dimensional, unstructured, context-dependent, ambiguous, and non-deterministic. Bridge technologies in NLP transform unstructured text into structured numerical representations suitable for machine learning algorithms.

```text
+-----------------------------------------------------------------------------------+
|                                  NLP Pipeline                                     |
| Raw Text --> Tokenization --> Normalization --> Vectorization --> Model --> Output|
+-----------------------------------------------------------------------------------+
```

**Text Hierarchy:**
1. **Corpus ($D$):** A large collection of structured text documents (e.g., all Wikipedia articles, Twitter feeds, or customer reviews).
2. **Document ($d \in D$):** A single coherent unit of text within a corpus (e.g., one essay, blog post, or email).
3. **Sentence ($s \in d$):** A single grammatical sequence of words terminated by end-of-sentence markers (`.`, `!`, `?`).
4. **Token ($t \in s$):** The fundamental atomic unit processed by NLP algorithms (words, subwords, characters, or punctuation).
5. **Character / Subword:** Atomic alphabetic/numeric characters or sub-morphemic units used in modern subword tokenizers (e.g., Byte-Pair Encoding).

**Subword Tokenization Algorithms:**
- **Byte-Pair Encoding (BPE):** Iteratively replaces the most frequent pair of consecutive bytes/characters with a new unified token. Used by OpenAI GPT models.
- **WordPiece:** Similar to BPE, but merges character pairs based on maximum likelihood estimation rather than raw frequency. Used by BERT.
- **Unigram Language Model:** Starts with a large vocabulary of subwords and iteratively prunes candidates to maximize corpus likelihood.

**Key NLP Challenges:**
- **Ambiguity & Polysemy:** Words having multiple meanings depending on context (e.g., "bank of a river" vs. "financial bank").
- **Synonymy:** Different words sharing identical or near-identical meanings (e.g., "huge" vs. "enormous").
- **Out-of-Vocabulary (OOV) Words:** Novel terms, slang, or typos absent from training vocabularies.
- **Sarcasm & Sentiment Context:** High dependency on tone, sarcasm, cultural context, and negation handling.

---

## 2. Text Preprocessing

Text preprocessing transforms raw, noisy text into clean, normalized token sequences.

### Step 1 – Text Cleaning & Normalization
1. **Case Normalization:** Converting text to lowercase to reduce vocabulary cardinality (e.g., `"Apple"` $\to$ `"apple"`).
2. **Punctuation & Special Character Removal:** Stripping non-alphanumeric noise using regex patterns (`re.sub(r'[^\w\s]', '', text)`).
3. **Whitespace Stripping:** Trimming leading, trailing, and duplicate spaces.
4. **Stop-Word Removal:** Eliminating high-frequency, low-information function words (`"the"`, `"is"`, `"at"`, `"which"`).

### Step 2 – Tokenization, Stemming & Lemmatization

| Technique | Method | Example Output | Pros & Cons |
|---|---|---|---|
| **Stemming** | Heuristic truncation of word affixes using crude rules (e.g., Porter Stemmer, Snowball Stemmer). | `"caring"`, `"cares"`, `"carefully"` $\to$ `"care"` / `"car"` | **Pros:** Extremely fast.<br />**Cons:** Produces non-dictionary stems (under-stemming / over-stemming). |
| **Lemmatization** | Uses morphological analysis and vocabulary dictionaries (e.g., WordNet, spaCy) with Part-of-Speech (POS) tags. | `"better"` $\to$ `"good"`<br />`"running"` (verb) $\to$ `"run"` | **Pros:** Returns valid base dictionary words (lemmas).<br />**Cons:** Computationally slower; requires POS context. |

```python
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Python Cleaning Pipeline Example
def preprocess_text(text: str) -> list[str]:
    # 1. Lowercase & Regex clean
    cleaned_text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    # 2. Tokenize
    tokens = word_tokenize(cleaned_text)
    # 3. Filter Stopwords & Lemmatize
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    
    clean_tokens = [
        lemmatizer.lemmatize(token, pos='v') 
        for token in tokens 
        if token not in stop_words
    ]
    return clean_tokens
```

### Step 3 – Feature Extraction (Vectorization)

#### A. Bag-of-Words (BoW) Model
BoW constructs a global vocabulary $V$ of unique terms across all documents and represents each document as an $N$-dimensional frequency vector $\mathbf{v} \in \mathbb{R}^{|V|}$.

*Example Documents:*
- $d_1$: `"I like to drink apple juice."`
- $d_2$: `"My friend also likes mango juice."`

*BoW Frequency Matrix:*

$$
\begin{array}{l|ccccccc}
\text{Document} & \text{apple} & \text{drink} & \text{friend} & \text{juice} & \text{like/likes} & \text{mango} & \text{friend} \\
\hline
d_1 & 1 & 1 & 0 & 1 & 1 & 0 & 0 \\
d_2 & 0 & 0 & 1 & 1 & 1 & 1 & 1 \\
\end{array}
$$

*Limitation:* BoW suffers from the **Curse of Dimensionality**, high sparsity, and completely ignores word order and semantic context.

#### B. TF-IDF (Term Frequency - Inverse Document Frequency)
TF-IDF measures how important a word $t$ is to a specific document $d$ relative to an entire corpus $D$.

$$
\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D)
$$

1. **Term Frequency (TF):** Proportional frequency of term $t$ in document $d$:

$$
\text{TF}(t, d) = \frac{f_{t,d}}{\sum_{t' \in d} f_{t',d}}
$$

2. **Inverse Document Frequency (IDF):** Logarithmic measure of term rarity across the corpus:

$$
\text{IDF}(t, D) = \log\left( \frac{|D|}{|\{d \in D : t \in d\}| + 1} \right)
$$

*(Smooth IDF formula adds $+1$ to avoid division-by-zero).*

*Key Intuition:* Common words across all documents (e.g., `"juice"`) receive an IDF near zero, whereas rare, domain-defining terms receive higher weights.

---

## 3. Machine Learning Basics

Machine Learning (ML) algorithms build mathematical models based on sample training data to make predictions or decisions without being explicitly programmed.

### Linear Regression
Linear Regression models the relationship between a dependent continuous target $y$ and one or more independent explanatory features $\mathbf{x} = [x_1, x_2, \dots, x_n]^T$.

**Hypothesis Function:**

$$
h_\theta(\mathbf{x}) = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \dots + \theta_n x_n = \boldsymbol{\theta}^T \mathbf{x}
$$

**Cost Function (Mean Squared Error - MSE):**

$$
J(\boldsymbol{\theta}) = \frac{1}{2m} \sum_{i=1}^{m} \left( h_\theta(\mathbf{x}^{(i)}) - y^{(i)} \right)^2
$$

**Optimization via Gradient Descent:**

$$
\theta_j := \theta_j - \alpha \frac{\partial J(\boldsymbol{\theta})}{\partial \theta_j} = \theta_j - \frac{\alpha}{m} \sum_{i=1}^{m} \left( h_\theta(\mathbf{x}^{(i)}) - y^{(i)} \right) x_j^{(i)}
$$

*(where $\alpha$ represents the learning rate).*

### Model Evaluation & Generalization

```text
 Underfitting (High Bias)       Balanced (Optimal Fit)       Overfitting (High Variance)
  +----------------------+      +----------------------+      +----------------------+
  |  o        o          |      |  o        o          |      |  o-----\  /o         |
  |   \____/             |      |   \______/           |      |   \    \/           |
  |        o       o     |      |        o       o     |      |    \___o______o     |
  +----------------------+      +----------------------+      +----------------------+
```

- **Overfitting (High Variance):** Model memorizes noise and outliers in training data. Performance is exceptional on training data ($E_{\text{train}} \approx 0$) but degrades severely on validation/test sets ($E_{\text{test}} \gg 0$).
  - *Remedies:* Add L1 (Lasso) / L2 (Ridge) regularization, reduce model capacity, add data augmentation, apply early stopping.
- **Underfitting (High Bias):** Model is too simplistic to capture the underlying dataset trends ($E_{\text{train}}$ and $E_{\text{test}}$ are both high).
  - *Remedies:* Increase model capacity, engineer richer features, reduce regularization penalties.
- **Bias-Variance Tradeoff:**

$$
\text{Expected Total Error} = \text{Bias}^2 + \text{Variance} + \sigma^2 \quad (\text{Irreducible Noise})
$$

### Model Validation: Cross-Validation
- **K-Fold Cross-Validation:** Splits dataset $D$ into $K$ equal non-overlapping subsets (folds). The model is trained on $K-1$ folds and validated on the remaining $1$ fold, repeated $K$ times. Overall metrics are averaged.
- **Stratified K-Fold:** Ensures each fold maintains identical class target distributions as the original dataset (crucial for imbalanced classification tasks).

---

## 4. Decision Trees

Decision Trees are non-parametric supervised learning models that partition feature space into axis-aligned hyperplanes based on decision rules.

```text
                 [ Feature X1 <= 3.5? ]
                    /              \
                 Yes                No
                 /                    \
     [ Feature X2 <= 1.2? ]        ( Leaf Node: Class B )
       /              \
     Yes               No
     /                  \
( Class A )         ( Class B )
```

### Splitting Criteria Mathematics

#### 1. Gini Impurity
Measures the probability of incorrectly classifying a randomly chosen element from a node $S$:

$$
\text{Gini}(S) = 1 - \sum_{i=1}^{C} p_i^2
$$

*(where $p_i$ is the fraction of items belonging to class $i$ among $C$ total classes. Pure node $\text{Gini} = 0$, maximum impurity for binary split $= 0.5$).*

#### 2. Entropy
Measures the disorder or uncertainty within node $S$:

$$
H(S) = -\sum_{i=1}^{C} p_i \log_2(p_i)
$$

*(Pure node $H(S) = 0$, maximum uncertainty for binary split $= 1.0$).*

#### 3. Information Gain (IG)
Calculates the expected reduction in entropy resulting from splitting node $S$ along feature $A$:

$$
\text{IG}(S, A) = H(S) - \sum_{v \in \text{Values}(A)} \frac{|S_v|}{|S|} H(S_v)
$$

### Pruning Strategies (Preventing Overfitting)
1. **Pre-Pruning (Early Stopping):** Stops tree growth prior to full expansion using constraints:
   - `max_depth`: Limits maximum tree depth.
   - `min_samples_split`: Minimum number of samples required to split an internal node.
   - `min_samples_leaf`: Minimum number of samples required at a leaf node.
2. **Post-Pruning (Cost-Complexity Pruning):** Grows an unconstrained tree $T_0$ fully, then minimizes cost-complexity objective:

$$
R_\alpha(T) = R(T) + \alpha |T|
$$

*(where $R(T)$ is total leaf node sub-tree error, $|T|$ is the number of terminal leaves, and $\alpha \ge 0$ is the complexity penalty hyperparameter).*

### Ensemble Extensions
- **Random Forest:** Bagging (Bootstrap Aggregating) ensemble of randomized decision trees with random feature selection per split. Reduces model variance.
- **Gradient Boosted Trees (XGBoost, LightGBM, CatBoost):** Boosting ensemble that iteratively trains new decision trees on the residual errors (pseudo-residuals) of existing ensembles.

---

## 5. Neural Networks & Deep Learning

Deep Learning models use multi-layered Artificial Neural Networks (ANNs) to learn hierarchical features directly from raw data representations.

```text
  Input Layer          Hidden Layer          Output Layer
    (x1)  \           /   (a1)   \
           \===[W1]==>            \===[W2]===>  (y_hat)
    (x2)  /           \   (a2)   /
```

### The Perceptron Model
The fundamental single-neuron building block:

$$
\hat{y} = \sigma\left( \sum_{j=1}^{n} w_j x_j + b \right) = \sigma(\mathbf{w}^T \mathbf{x} + b)
$$

### Forward Propagation
For layer $l \in \{1, 2, \dots, L\}$:

$$
\mathbf{z}^{[l]} = \mathbf{W}^{[l]} \mathbf{a}^{[l-1]} + \mathbf{b}^{[l]}
$$

$$
\mathbf{a}^{[l]} = g^{[l]}\left( \mathbf{z}^{[l]} \right)
$$

*(where $\mathbf{a}^{[0]} = \mathbf{x}$ input feature vector, $\mathbf{W}^{[l]}$ is the weight matrix, $\mathbf{b}^{[l]}$ is the bias vector, and $g^{[l]}$ is the non-linear activation function).*

### Backpropagation & Chain Rule
Backpropagation calculates partial derivatives of the global loss function $\mathcal{L}$ with respect to all network parameters via calculus chain rule:

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{W}^{[l]}} = \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{[l]}} \cdot \frac{\partial \mathbf{z}^{[l]}}{\partial \mathbf{W}^{[l]}} = \boldsymbol{\delta}^{[l]} (\mathbf{a}^{[l-1]})^T
$$

$$
\boldsymbol{\delta}^{[l]} = \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{[l]}} = \left( (\mathbf{W}^{[l+1]})^T \boldsymbol{\delta}^{[l+1]} \right) \odot g'^{[l]}(\mathbf{z}^{[l]})
$$

### Activation Functions Summary

| Function | Equation | Output Range | Key Characteristics & Use Cases |
|---|---|---|---|
| **Sigmoid** | $\sigma(z) = \frac{1}{1 + e^{-z}}$ | $(0, 1)$ | Used in binary output classification. Prone to **Vanishing Gradient** for large $\vert z \vert$. |
| **Tanh** | $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$ | $(-1, 1)$ | Zero-centered output; faster convergence than sigmoid, but still suffers vanishing gradients. |
| **ReLU** | $f(z) = \max(0, z)$ | $[0, \infty)$ | Default hidden layer activation. Fast computation; avoids vanishing gradient for positive values. Prone to **Dying ReLU** for non-positive inputs. |
| **Leaky ReLU** | $f(z) = \max(\alpha z, z), \, \alpha = 0.01$ | $(-\infty, \infty)$ | Fixes Dying ReLU by allowing small non-zero gradients for negative inputs. |
| **Softmax** | $\sigma(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{k=1}^K e^{z_k}}$ | $(0, 1), \, \sum p_i = 1$ | Used in multi-class classification output layers to produce normalized probability distributions. |

### Loss Functions & Optimizers
- **Binary Cross-Entropy (BCE):** $\mathcal{L}(y, \hat{y}) = -\left[ y \log(\hat{y}) + (1-y) \log(1-\hat{y}) \right]$
- **Categorical Cross-Entropy (CCE):** $\mathcal{L}(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{i=1}^K y_i \log(\hat{y}_i)$
- **Optimizers:**
  - **SGD with Momentum:** Accelerates gradient vectors in relevant directions and dampens oscillations using running average velocity: $v_{t} = \beta v_{t-1} + (1-\beta)\nabla_\theta J(\theta)$.
  - **Adam (Adaptive Moment Estimation):** Combines Momentum (1st moment $m_t$) and RMSprop (2nd moment $v_t$) with bias correction:

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2
$$

$$
\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t
$$

---

## 6. Word Embeddings, Transformers & BERT

### Dense Word Embeddings vs. Sparse Vectorization
Traditional sparse vectors (One-Hot / BoW) treat words as discrete orthogonal symbols ($\mathbf{v}_{\text{cat}} \cdot \mathbf{v}_{\text{dog}} = 0$). Dense word embeddings map words into continuous low-dimensional spaces $\mathbb{R}^d$ ($d \in [100, 1024]$), capturing semantic analogies (e.g., $\mathbf{v}_{\text{King}} - \mathbf{v}_{\text{Man}} + \mathbf{v}_{\text{Woman}} \approx \mathbf{v}_{\text{Queen}}$).

### Word2Vec Architectures
1. **Continuous Bag-of-Words (CBOW):** Predicts a target word $w_t$ given surrounding context words $(w_{t-c}, \dots, w_{t+c})$. Fast, effective for frequent words.
2. **Skip-gram:** Predicts surrounding context words $(w_{t-c}, \dots, w_{t+c})$ given a single input target word $w_t$. Performs better on small datasets and rare words.
3. **Training Accelerations:** Uses **Negative Sampling** (replaces full Softmax over vocabulary $V$ with binary logistic regressions) or **Hierarchical Softmax** (uses binary Huffman trees).

### Vector Similarity Metrics
**Cosine Similarity:** Measures the cosine of the angle between two embedding vectors $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$:

$$
\text{Sim}(\mathbf{u}, \mathbf{v}) = \cos(\theta) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|} = \frac{\sum_{i=1}^{d} u_i v_i}{\sqrt{\sum_{i=1}^{d} u_i^2} \sqrt{\sum_{i=1}^{d} v_i^2}}
$$

*(Range $[-1, 1]$. Value $1.0$ indicates identical orientation; $0$ indicates orthogonality).*

### Transformer Architecture & Self-Attention

Transformers (Vaswani et al., 2017) replace sequential recurrent models (RNNs/LSTMs) with parallelizable attention mechanisms.

```text
       Query (Q), Key (K), Value (V)
                   |
     [ MatMul Q x K^T / sqrt(d_k) ]
                   |
           [ Softmax Matrix ]
                   |
        [ MatMul Weight x V ]  -->  Attention Output
```

**Scaled Dot-Product Attention:**

$$
\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left( \frac{\mathbf{Q} \mathbf{K}^T}{\sqrt{d_k}} \right) \mathbf{V}
$$

*(where $\mathbf{Q} = \mathbf{X} \mathbf{W}_Q$, $\mathbf{K} = \mathbf{X} \mathbf{W}_K$, $\mathbf{V} = \mathbf{X} \mathbf{W}_V$ represent Query, Key, and Value matrices, and $\sqrt{d_k}$ prevents scaling gradients from vanishing during softmax).*

**Multi-Head Attention:** Projects queries, keys, and values into $h$ independent subspace representations:

$$
\text{MultiHead}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) \mathbf{W}^O
$$

$$
\text{where } \text{head}_i = \text{Attention}(\mathbf{Q}\mathbf{W}_i^Q, \mathbf{K}\mathbf{W}_i^K, \mathbf{V}\mathbf{W}_i^V)
$$

### BERT (Bidirectional Encoder Representations from Transformers)
BERT is an Encoder-only transformer model designed to learn deep bidirectional representations by joint conditioning across all self-attention layers.

**Pre-training Tasks:**
1. **Masked Language Modeling (MLM):** Masks 15% of input tokens with a `[MASK]` token and trains the network to predict masked tokens based on left and right context.
2. **Next Sentence Prediction (NSP):** Binary classification task predicting whether Sentence B logically follows Sentence A in text corpora.

---

## 7. LLMs & Vector Databases

### Large Language Models (LLMs)
LLMs are deep neural networks (typically billion-parameter scale Decoder-only Transformers such as GPT-4, Llama 3, Claude 3) pre-trained on massive text corpora using self-supervised autoregressive language modeling objectives:

$$
\mathcal{L}_{\text{AR}}(\theta) = -\sum_{i=1}^N \log P(x_i \mid x_1, x_2, \dots, x_{i-1}; \theta)
$$

**Generation Inference Decoding Parameters:**
- **Temperature ($T$):** Scales logit probabilities before Softmax ($\frac{z_i}{T}$). Lower values ($T \to 0$) yield deterministic, focused text; higher values ($T > 0.8$) encourage randomness and creativity.
- **Top-$k$ Sampling:** Restricts token selection to the top $k$ most probable candidate tokens.
- **Top-$p$ (Nucleus) Sampling:** Accumulates tokens until their cumulative probability exceeds threshold $p$ (e.g., $p = 0.9$).

### Vector Databases & Approximate Nearest Neighbor (ANN) Search
Vector Databases store high-dimensional embeddings and execute similarity searches at scale with sub-linear response latency.

**Vector Indexing Algorithms:**
- **HNSW (Hierarchical Navigable Small World):** Multi-layer graph-based structure offering exceptional recall-latency tradeoffs.
- **IVF (Inverted File Index):** Partitions vector space into Voronoi cells using $k$-means clustering, searching only nearest centroid clusters.
- **Flat Index:** Exact brute-force $O(N)$ pairwise distance calculation (high precision, low scale).

**Popular Vector DBs:** Pinecone, Milvus, Qdrant, Chroma, Weaviate, FAISS (Facebook AI Similarity Search).

### Retrieval-Augmented Generation (RAG) System Architecture

```text
User Query ---> Query Embedding ---> Vector DB (ANN Search) ---> Retrieved Top-K Context
                                                                        |
                                                                        v
Response <--- LLM Generation <--- Prompt (Query + Context Matrix) <-----+
```

1. **Ingestion & Chunking:** Documents are split into semantic chunks (e.g., 512 tokens with 10% overlap).
2. **Vector Indexing:** Chunks are encoded via embedding models (e.g., `text-embedding-3-small`) into vector DBs.
3. **Retrieval Phase:** User query is vectorized, and top-$k$ relevant chunks are retrieved via Cosine/L2 distance metric.
4. **Augmented Prompting:** Context chunks are dynamically injected into the LLM system prompt for grounded, hallucination-free generation.

---

## 8. Databases & Authentication Basics

### Relational (SQL) vs. Non-Relational (NoSQL) Databases

| Feature | Relational Databases (SQL) | Non-Relational Databases (NoSQL) |
|---|---|---|
| **Data Model** | Structured tables with fixed schemas, columns, and foreign key relations. | Flexible dynamic structures (Document, Key-Value, Column-Family, Graph). |
| **Examples** | PostgreSQL, MySQL, SQLite, Oracle DB, SQL Server. | MongoDB, Redis, Cassandra, Neo4j, DynamoDB. |
| **Consistency Guarantee** | **ACID** (Atomicity, Consistency, Isolation, Durability). | **BASE** (Basically Available, Soft-state, Eventual consistency). |
| **Scaling Mechanism** | Primarily **Vertical Scaling** (Scale Up CPU/RAM). | Native **Horizontal Scaling** (Scale Out Sharding). |

### Schema Design & Normalization Rules
1. **First Normal Form (1NF):** Table columns contain atomic (indivisible) values; no repeating groups.
2. **Second Normal Form (2NF):** Satisfies 1NF, and all non-key attributes are fully dependent on the primary key.
3. **Third Normal Form (3NF):** Satisfies 2NF, and no non-key attribute depends transitively on another non-key attribute.

### Password Security & PII Protection
- **Never Store Passwords in Plaintext!**
- **Cryptographic Password Hashing:** Use slow, memory-hard adaptive hashing algorithms: **Argon2id**, **bcrypt**, or **PBKDF2**.
- **Salt & Pepper:**
  - **Salt:** A unique, random string concatenated to each user's password prior to hashing to defeat precomputed Rainbow Table attacks.
  - **Pepper:** A secret key stored outside the database (e.g., in Key Vault/HSM) appended to all hashes.

```text
Plaintext Password + Unique Salt + Secret Pepper ---> [ Bcrypt / Argon2id ] ---> Stored Hash
```

### Authentication & Authorization Protocols
- **Authentication (AuthN):** Verifying *who a user is* (e.g., Passwords, WebAuthn/Biometrics, MFA TOTP tokens).
- **Authorization (AuthZ):** Verifying *what permissions a user has* (e.g., RBAC - Role-Based Access Control, ABAC - Attribute-Based Access Control).
- **Session-Based vs. Token-Based Authentication:**
  - **Session-Based:** Server stores session state in memory/Redis and sends a `SessionID` cookie to the browser.
  - **JSON Web Tokens (JWT):** Stateless token composed of `Header.Payload.Signature`. Digitally signed via HMAC-SHA256 or RSA/ECDSA public-private keypairs.

---

## 9. System Design: Load Balancing & Auto Scaling

### Load Balancing Concepts & Algorithms
Load Balancers (LBs) act as single points of entry distributing client traffic across server fleets to optimize resource utilization and eliminate single points of failure (SPOF).

```text
Client Traffic ---> Load Balancer (ALB / NLB) ---> [ EC2 Instance 1 ]
                                              ---> [ EC2 Instance 2 ]
                                              ---> [ EC2 Instance 3 ]
```

**Common Balancing Algorithms:**
- **Round Robin:** Sequential request distribution.
- **Weighted Round Robin:** Assigns traffic proportional to node capacity weights.
- **Least Connections:** Routes new requests to the instance handling the fewest active connections.
- **IP Hash:** Hashes client IP to ensure session stickiness to specific backend nodes.

### Layer 4 (Network) vs. Layer 7 (Application) Load Balancing

| Metric | Layer 4 Load Balancing (NLB) | Layer 7 Load Balancing (ALB) |
|---|---|---|
| **OSI Layer** | Transport Layer (TCP/UDP). | Application Layer (HTTP/HTTPS/gRPC). |
| **Routing Factors** | IP addresses, TCP ports. | HTTP Headers, URL Paths, Cookies, Query Parameters. |
| **Performance** | Ultra-high performance (millions of requests/sec), ultra-low latency. | Content-aware routing; slightly higher latency due to TLS termination and header parsing. |
| **AWS Service** | **Network Load Balancer (NLB)**. | **Application Load Balancer (ALB)**. |

### AWS Auto Scaling & Elasticity
Auto Scaling Groups (ASG) dynamically scale the number of running EC2 instances up or down based on real-time metrics.

- **Scaling Strategies:**
  - **Target Tracking Scaling:** Maintains a specific target metric (e.g., keep average CPU utilization at 60%).
  - **Step Scaling:** Scales incrementally based on threshold step adjustments (e.g., if CPU > 80% add 2 instances; if CPU > 90% add 4 instances).
  - **Scheduled Scaling:** Pre-scales infrastructure ahead of predictable traffic spikes.
- **Scaling Dimensions:**
  - **Horizontal Scaling (Scaling Out/In):** Adding or removing compute instances/pods.
  - **Vertical Scaling (Scaling Up/Down):** Upgrading or downgrading an individual instance's hardware spec (vCPU/RAM).
- **Key Infrastructure Components:**
  - **AMI (Amazon Machine Image):** Standardized, pre-configured root disk image containing OS, dependencies, code, and configurations.
  - **Launch Template:** Defines instance configuration parameters (AMI ID, instance type, key pairs, security groups, user-data scripts).
  - **Target Group & Health Checks:** Target Groups route requests to registered targets. LBs perform periodic HTTP/TCP health checks; unhealthy targets are automatically deregistered and replaced by ASG.

---

## 10. AWS Hands-On: Hosting a Website

### Option A: Static Website Hosting via AWS S3 + CloudFront
1. **S3 Storage:** Create an S3 bucket with the exact domain name. Enable S3 Static Website Hosting (`index.html` and `error.html`).
2. **Public Policy:** Attach public-read bucket policy:
   ```json
   {
     "Version": "2012-10-17",
     "Statement": [
       {
         "Sid": "PublicReadGetObject",
         "Effect": "Allow",
         "Principal": "*",
         "Action": "s3:GetObject",
         "Resource": "arn:aws:s3:::your-bucket-name/*"
       }
     ]
   }
   ```
3. **CloudFront CDN:** Provision a CloudFront Distribution pointing to S3. Enable Origin Access Control (OAC) to restrict direct S3 public access and enforce HTTPS redirect.

### Option B: Dynamic Hosting via AWS EC2 + Nginx Web Server
1. Provision Ubuntu Linux EC2 instance within a VPC Public Subnet. Attach Security Group permitting TCP ports `22` (SSH), `80` (HTTP), and `443` (HTTPS).
2. Install Nginx and configure website root directory:
   ```bash
   sudo apt update && sudo apt install -y nginx
   sudo mkdir -p /var/www/yoursite
   sudo chown -R $USER:$USER /var/www/yoursite
   ```
3. Nginx Server Block Configuration (`/etc/nginx/sites-available/yoursite`):
   ```nginx
   server {
       listen 80;
       server_name yourdomain.com www.yourdomain.com;
       root /var/www/yoursite;
       index index.html index.htm;

       location / {
           try_files $uri $uri/ =404;
       }

       location /api/ {
           proxy_pass http://localhost:8080/;
           proxy_set_header Host $host;
           proxy_set_header X-Real-IP $remote_addr;
           proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
       }
   }
   ```
   *Enable config:* `sudo ln -s /etc/nginx/sites-available/yoursite /etc/nginx/sites-enabled/ && sudo systemctl reload nginx`

### SSL, DNS & Production Setup
1. **AWS Certificate Manager (ACM):** Request a public wildcard SSL certificate (`*.yourdomain.com`). Complete DNS ownership validation.
2. **Route 53 DNS Configuration:** Create an **Alias A Record** pointing your apex domain directly to the CloudFront Distribution URL or ALB DNS name.
3. **CloudWatch Alarms:** Configure billing alarm thresholds (e.g., trigger SNS email alert if estimated monthly charge exceeds $10.00).

---

## 11. Networking: IP Addressing & Subnetting

### IPv4 Address Structure
An IPv4 address consists of 32 bits, divided into 4 octets (8 bits each) separated by dots (e.g., `192.168.1.1`).

$$
\text{Total IPv4 Addresses} = 2^{32} = 4,294,967,296
$$

### Classful IP Addressing Architecture

| Class | 1st Octet Range | Default Subnet Mask | Default CIDR | Network / Host Bits | Use Case |
|---|---|---|---|---|---|
| **Class A** | $1 - 126$ | `255.0.0.0` | `/8` | 8 Net / 24 Host | Massive enterprise networks (16.7M hosts/net). |
| **Class B** | $128 - 191$ | `255.255.0.0` | `/16` | 16 Net / 16 Host | Medium/large networks (65,534 hosts/net). |
| **Class C** | $192 - 223$ | `255.255.255.0` | `/24` | 24 Net / 8 Host | Small local networks (254 hosts/net). |
| **Class D** | $224 - 239$ | N/A | N/A | Reserved | Multicast traffic streaming. |
| **Class E** | $240 - 255$ | N/A | N/A | Reserved | Experimental / Research purposes. |

*(Note: Loopback address range `127.0.0.0/8` is reserved for host testing).*

### Public vs. Private IP Address Space (RFC 1918)
Private IP addresses are non-routable on the public Internet and reserved for internal Local Area Networks (LANs):
- `10.0.0.0` – `10.255.255.255` (`10.0.0.0/8`)
- `172.16.0.0` – `172.31.255.255` (`172.16.0.0/12`)
- `192.168.0.0` – `192.168.255.255` (`192.168.0.0/16`)
- **APIPA (Automatic Private IP Addressing):** `169.254.0.0/16` auto-assigned when DHCP server discovery fails.

### Subnetting & CIDR Math
Classless Inter-Domain Routing (CIDR) replaces rigid classful limits with flexible prefix lengths (`/N`).

- **Usable Hosts Formula:**

$$
\text{Usable Hosts} = 2^{(32 - N)} - 2
$$

*(Subtract 2 for Network ID and Broadcast Address).*

*Worked Subnetting Example: Given `192.168.1.0/26`:*
- Subnet Prefix $N = 26 \implies$ Host bits $= 32 - 26 = 6$ bits.
- Total Addresses $= 2^6 = 64$.
- Usable Hosts $= 64 - 2 = 62$ hosts.
- Subnet Mask $= \mathbf{255.255.255.192}$.
- Block Size $= 256 - 192 = 64$.
- **Subnet Ranges:**
  - *Subnet 0:* Network ID `192.168.1.0`, Usable IP `192.168.1.1` – `192.168.1.62`, Broadcast `192.168.1.63`.
  - *Subnet 1:* Network ID `192.168.1.64`, Usable IP `192.168.1.65` – `192.168.1.126`, Broadcast `192.168.1.127`.

---

## 12. Python Fundamentals

### Recursion & Call Stack Execution
Recursion is a programming technique where a function calls itself to solve smaller instances of the same problem.

**Two Essential Components:**
1. **Base Case:** Terminal condition stopping recursive execution loops.
2. **Recursive Step:** Reduces problem size toward the base case.

```python
def factorial(n: int) -> int:
    # 1. Base Case
    if n <= 1:
        return 1
    # 2. Recursive Step
    return n * factorial(n - 1)
```

*Call Stack Trace for `factorial(3)`:*
`factorial(3)` $\to$ `3 * factorial(2)` $\to$ `3 * (2 * factorial(1))` $\to$ `3 * (2 * 1) = 6`.
*(Missing base cases result in `RecursionError: maximum recursion depth exceeded`).*

### Variable Scope & The LEGB Rule
Python resolves variable namespace bindings using the **LEGB** lookup hierarchy:

```text
[ L ] Local       --> Variables defined inside current function block.
[ E ] Enclosing   --> Variables in outer enclosing scope of nested functions.
[ G ] Global      --> Top-level module variables.
[ B ] Built-in    --> Predefined Python names (len, range, print).
```

*Scope Modification Keywords:*
- `global var_name`: Allows modifying top-level module variables inside local functions.
- `nonlocal var_name`: Allows modifying variables in enclosing function scopes within nested inner functions.

### Decorators & Closure Mechanics
Decorators are higher-order functions taking a function object as an argument and returning an enhanced wrapper function without modifying the original source code.

```python
import functools
import time
from typing import Callable, Any

def timer_decorator(func: Callable) -> Callable:
    @functools.wraps(func)  # Preserves metadata (docstrings, function name)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        execution_time = time.perf_counter() - start_time
        print(f"[TIMING] {func.__name__} executed in {execution_time:.6f}s")
        return result
    return wrapper

@timer_decorator
def compute_squares(n: int) -> list[int]:
    return [i ** 2 for i in range(n)]
```

### Lambda Functions & Functional Mapping
Anonymous inline functions defined with `lambda` syntax:

```python
# Lambda syntax: lambda arguments: expression
multiply = lambda x, y: x * y

numbers = [1, 2, 3, 4, 5, 6]
# Filter even numbers
evens = list(filter(lambda x: x % 2 == 0, numbers))  # [2, 4, 6]
# Map square transformation
squares = list(map(lambda x: x ** 2, numbers))       # [1, 4, 9, 16, 25, 36]
```

---

## 13. Claude & AI Developer Tools

### Modern Agentic AI Architecture
Agentic workflows transition AI interaction from passive single-turn prompting to autonomous multi-step reasoning, tool execution, state management, and environment interaction loops.

```text
       +-----------------------------------------------------+
       |                  Agentic Loop                       |
       |  User Goal --> Plan --> Call Tool --> Observe Result|
       |                  ^                         |        |
       |                  +-- Refine / Continue ----+        |
       +-----------------------------------------------------+
```

### Claude Developer Tools Ecosystem
- **Claude Code (CLI Agent):** Terminal-native AI coding assistant. Operates directly within git repositories to analyze codebases, edit multi-file software projects, execute tests, diagnose command errors, and perform automated code refactoring via agentic tool calls.
- **Claude Console & Workbench:** Enterprise playground interface for rapid prompt engineering, system prompt optimization, model testing (Claude 3.5 Sonnet, Claude 3 Opus), fine-tuning parameters, and managing API credentials.

### Key Prompt Engineering Principles
1. **System Prompt Persona:** Assigning distinct domain expertise and strict context boundaries.
2. **Few-Shot Prompting:** Providing input-output demonstration pairs prior to task execution.
3. **Chain-of-Thought (CoT):** Forcing models to articulate step-by-step reasoning (`<thought>` tags) before returning final answers.
4. **Structured Outputs:** Demanding JSON/XML schemas for reliable API integration parsing.

---

## 14. Other Notes — Newborn Care & Nursing Basics

*(Preserved medical & nursing study topics organized from notebook reference materials).*

### Pharmacology & Endocrine Diagnostics
- **Lithium Therapy:** Mood stabilizer used in Bipolar Disorder. Requires strict serum level monitoring ($0.6 - 1.2\text{ mEq/L}$). Early dermatological adverse effects include **acneiform eruptions** and folliculitis; toxic signs include coarse tremors, ataxia, and polyuria.
- **Hypothyroidism Clinical Profile:** Caused by thyroid hormone deficiency ($T_3/T_4$). Clinical signs include cold intolerance, weight gain despite poor appetite, bradycardia, lethargy, constipation, and non-pitting edema (myxedema).

### Neonatal Scalp Swellings Comparison

| Condition | Pathophysiology & Location | Crosses Suture Lines? | Timing & Resolution | Complications |
|---|---|---|---|---|
| **Caput Succedaneum** | Edematous fluid accumulation in subcutaneous tissue above periosteum. | **Yes** | Present at birth; resolves spontaneously in 24–48 hours. | Minimal risk. |
| **Cephalohematoma** | Subperiosteal blood collection bound by periosteum bone margins. | **No** | Appears several hours/days after birth; resolves in weeks. | Risk of **Neonatal Jaundice** & hyperbilirubinemia due to RBC breakdown. |
| **Subgaleal Hemorrhage** | Rupture of emissary veins into loose subgaleal aponeurosis. | **Yes** | Rapidly expanding swelling after birth. | **Medical Emergency:** High risk of severe hypovolemic shock & blood loss. |

### Neonatal Dermatology & Auditory Physiology
- **Impetigo Neonatorum:** Highly contagious neonatal bacterial skin infection caused by *Staphylococcus aureus* or *Streptococcus pyogenes*. Characterized by vesicular/bulla eruptions typically appearing on days 6–8 of life.
- **Vaginal Acidity Maintenance:** Newborn vaginal environment is colonized by **Lactobacilli (Döderlein's bacilli)**, which metabolize maternal glycogen stores into lactic acid, maintaining low pH to prevent bacterial vaginosis.
- **Auditory Transmission:** Sound waves strike the **tympanic membrane** (eardrum), transferring mechanical vibrations across the auditory ossicles (**Malleus $\to$ Incus $\to$ Stapes**) into the oval window of the fluid-filled inner ear cochlea.

### Physiology of Wound Healing

```text
+-------------------+      +-------------------+      +-------------------+
|  1. Inflammatory  | ---> |  2. Proliferative | ---> |   3. Maturation   |
|   Phase (Days 0-4)|      |   Phase (Days 4-21)|      |   Phase (Day 21+) |
+-------------------+      +-------------------+      +-------------------+
```

1. **Inflammatory Phase (Days 0–4):** Hemostasis (clot formation via fibrin) followed by neutrophil & macrophage infiltration for pathogen phagocytosis and debris clearance.
2. **Proliferative Phase (Days 4–21):** Fibroplasia, angiogenesis (new blood vessel growth), collagen deposition, granulation tissue formation, and re-epithelialization.
3. **Maturation / Remodeling Phase (Day 21 – 1+ Year):** Collagen type III is replaced by stronger collagen type I; cross-linking increases tensile strength.

### Psychological Defense Mechanisms
Involuntary ego copings protecting against anxiety following environmental adjustments:
- **Denial:** Refusing to acknowledge painful reality.
- **Displacement:** Redirecting emotional impulses toward a safer substitute target.
- **Projection:** Attributing unacknowledged personal thoughts/feelings onto others.
- **Rationalization:** Formulating logical, acceptable excuses for unacceptable behaviors.
- **Sublimation:** Re-channeling unhelpful drives into socially constructive activities.
