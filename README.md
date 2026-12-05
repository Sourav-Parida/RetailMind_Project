# RetailMind AI (Artificial Intelligence)

RetailMind is a learning project built in small steps. Each day adds a new
machine-learning feature to the same project.

## Project phases

- **Phase 1 - Customer churn (Days 1-5):** `phase-01-customer-churn`. Build, compare, and improve models that predict whether a customer may leave, ending with a neural network.
  D1: Logistic Regression | D2: Decision Tree, Random Forest, SVM (Support Vector Machine) | D3: model tuning of d2 | D4: feature engineering and Random Forest | D5: Keras ANN (Artificial Neural Network)
- **Phase 2 - Product vision (Days 6-8):** `phase-02-product-vision`. Classify product images and explain predictions.
  D6: CNN (Convolutional Neural Network) | D7: ResNet50 (50-layer Residual Network) | D8: Grad-CAM (Gradient-weighted Class Activation Mapping)
- **Phase 3 - Demand forecasting (Days 9-10):** `phase-03-demand-forecasting`. Predict next-day and seven-day sales from historical demand.
  D9: LSTM (Long Short-Term Memory) | D10: Seq2Seq (Sequence-to-Sequence) LSTM with attention
- **Phase 4 - Synthetic image augmentation (Day 11):** `phase-04-synthetic-image-augmentation`. Use a VAE (Variational Autoencoder) to generate and review candidate images for the underrepresented Free Items category.
- **Phase 5 - Text intelligence (Days 12-13):** `phase-05-text-intelligence`. Analyze review sentiment and explore support-ticket routing using BERT (Bidirectional Encoder Representations from Transformers) and a TF-IDF (Term Frequency-Inverse Document Frequency) baseline.
  D12: NLTK (Natural Language Toolkit), TF-IDF and Logistic Regression | D13: DistilBERT (Distilled BERT)
- **Phase 6 - Generative AI (Days 14-17):** `phase-06-generative-ai`. Use Gemini for customer support and product search, and generate marketing images and product variations using Stable Diffusion.
  D14: Gemini | D15: Stable Diffusion | D16: Stable Diffusion and video | D17: Gemini multimodal search and text-to-speech
- **Phase 7 - Retrieval-augmented support (Days 18-19):** `phase-07-retrieval-augmented-support`. Build a searchable product and policy knowledge base and use retrieved passages to answer questions. D18: Sentence Transformers and ChromaDB | D19: retrieval and Gemini
- **Phase 8 - Advanced RAG and retail agents (Days 20-22):** `phase-08-advanced-rag-and-retail-agents`. Evaluate hybrid retrieval, add transaction lookup tools, and coordinate specialist agents. D20: hybrid retrieval and RAGAS | D21: tool-calling agent | D22: LangGraph orchestration

The proposed Git tag for each phase is listed above. Tag only the phase merge
commit into `rebuild`; keep individual days as untagged commits. Day 11 is its
own phase and builds on the product-vision models from Phase 2.

### Results at a glance

Accuracy, precision, recall and F1 (F1-score) below are test scores unless marked as
cross-validation (CV). For churn, recall measures how many customers who
actually left the model identified. MAE (Mean Absolute Error) and RMSE (Root Mean Squared Error) measure forecast error, so
lower values are better.

- **Day 1 - Churn baseline:** Prepared Telco customer data and trained Logistic Regression to establish a starting point. Accuracy 73.81%, precision 50.43%, recall 78.34%, F1 61.36%, ROC-AUC (Receiver Operating Characteristic Area Under the Curve) 0.841.
- **Day 2 - Model comparison:** Compared Decision Tree, Random Forest and RBF (Radial Basis Function) SVM; SVM was selected for its highest CV recall, even though Random Forest had the highest test accuracy. Test accuracy: SVM 74.38%, Decision Tree 72.82%, Random Forest 78.14%. CV recall: SVM 77.93%, Decision Tree 48.76%, Random Forest 46.09%.
- **Day 3 - Model tuning:** Used grid search to tune all three Day 2 models and selected the tuned RBF SVM as the best by CV recall. Best CV recall: SVM 81.74%, Decision Tree 77.93%, Random Forest 72.78%. The selected SVM used C=0.5 and gamma=auto; its test accuracy was 72.39%. Test scores for the other tuned models were not saved.
- **Day 4 - Feature engineering:** Created additional customer features, selected the top 30 transformed features, and trained a new Random Forest. Its accuracy improved over the Day 3 SVM, while recall fell. Random Forest test accuracy 77.36%; CV recall 62.54%.
- **Day 5 - Churn neural network:** Trained a Keras ANN and compared it with the Day 4 Random Forest on the same test data. The ANN had higher accuracy but lower churn recall. ANN test accuracy 79.42%; Random Forest test accuracy 77.36%.
- **Day 6 - Image classification:** Trained one CNN on ten Fashion-MNIST clothing labels and another on six product catalog categories. These use different datasets. Fashion-MNIST accuracy 91.42%, loss 0.2383; catalog accuracy 66.88%, loss 1.0676.

- **Day 7 - Transfer learning:** Fine-tuned pretrained ResNet50 for the catalog and compared it with the Day 6 CNN on the same held-out photos. ResNet50 accuracy 92.93%, loss 0.1992; Day 6 CNN accuracy 66.88%, loss 1.0676.
- **Day 8 - Explainable vision:** Reused the Day 7 model and generated Grad-CAM heatmaps showing image regions that influenced predictions. No new classifier or accuracy score.
- **Day 9 - Demand forecasting:** Trained an LSTM on the previous 28 days of sales to predict next-day demand, evaluated across 500 store-item series. Test MAE 6.70 and RMSE 8.83 sales.
- **Day 10 - Multi-day forecasting:** Used a Seq2Seq LSTM with attention to forecast seven days and compared its first day against Day 9 on the same windows. Seven-day MAE 8.72 and RMSE 11.57 sales; one-day MAE 9.11 for Day 10 versus 6.62 for Day 9.

- **Day 11 - Image augmentation:** Trained a VAE on a subset of the rare Free Items category and generated candidates for classifier augmentation. The images were blurry, none were approved, and the classifier comparison was not run; no improvement was measured.

- **Day 12 - Review sentiment baseline:** Used NLTK, TF-IDF and Logistic Regression to classify positive and negative reviews and identify informative terms. The current saved script report records 87.50% accuracy; the Day 13 comparison report records 87.33% for its earlier baseline, on a separate split from Day 13.

- **Day 13 - Text intelligence:** Fine-tuned DistilBERT for review sentiment and a separate ticket router trained on keyword-derived weak labels. Sentiment accuracy 91.67%, macro F1 91.67%; ticket-router accuracy 33.65%, macro F1 29.84%. The router is not ready for real support tickets.

- **Day 14 - Gemini assistant:** Summarized 80 Amazon reviews and answered sample customer questions using store information. No benchmark saved.

- **Day 15 - Marketing imagery:** Used Stable Diffusion to generate a tote-bag marketing image from a prompt. No accuracy score.

- **Day 16 - Product variations and video:** Used Stable Diffusion to generate two variations of a product photo and combined them into a short video. No accuracy score.
- **Day 17 - Product search and voice:** Sent a sample of 10 product photos to Gemini for text-based matching and image comparison, then generated a spoken reply with text-to-speech. No benchmark saved.
- **Day 18 - RAG (Retrieval-Augmented Generation) knowledge base:** Split up to 200 catalog descriptions and a store policy into passages, embedded them with Sentence Transformers, and stored them in ChromaDB for semantic search. An example policy is used when no store policy is supplied; no benchmark saved.
- **Day 19 - RAG assistant:** Retrieved up to three Day 18 passages for each question and asked Gemini to answer with citations or say it does not know. Answers and citations should be checked against the displayed passages; no benchmark saved.

- **Day 20 - Advanced RAG (portal D34):** Adds keyword and vector retrieval, reranking, and a RAGAS comparison with Day 19. The comparison has not been run; no scores or winning configuration are recorded.

- **Day 21 - Retail agent (portal D35):** Adds historical order and product lookup tools and connects them to the RAG assistant. The dataset does not provide live inventory or delivery status.

- **Day 22 - Multi-agent orchestration (portal D36):** Routes requests among support, order and inventory specialists using LangGraph. The workflow has not been evaluated on real support cases.

## Set up the project

Install the project's Python packages:

```powershell
python -m pip install -r requirements.txt
```

### Customer dataset for Days 1–5

Download the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
This project uses `data/Telco_Customer_Churn/Telco-Customer-Churn.csv`.

The `Churn` column tells the model whether a customer left. Training uses
part of the data and keeps a separate test portion for evaluation.

### Product photos for Days 6–8

Fashion-MNIST is downloaded automatically by Keras when needed. For the
product catalog, download [Fashion Product Images Small](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)
and place the files like this:

```text
data\Fashion_Product_Images_Small\
    styles.csv
    images\
        15970.jpg
        ...
```

Put `archive.zip` directly in the catalog folder above and run
`python data/demo.py` from the project root to extract it there. Day 7 downloads
ResNet50's pretrained weights the first time it runs. Day 8 uses the saved
Day 7 model. Day 11 uses the same catalog and saved Day 7 model. Product
photos and downloaded model weights are not included in the repository.

### Sales datasets for Days 9–10

This project uses [Store Item Demand Forecasting](https://www.kaggle.com/competitions/demand-forecasting-kernels-only)
at `data/Store_Item_Demand_Forecasting/train.csv` (columns: `date,store,item,sales`).
[Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales)
could also be used for a similar exercise, but these loaders do not use it.

### Amazon reviews for Days 12–14

This project uses [Amazon Fine Food Reviews](https://www.kaggle.com/snap/amazon-fine-food-reviews)
at `data/Amazon_Fine_Food_Review/Reviews.csv` (columns: `Score,Summary,Text`).
Days 12?13 use 1?2 stars as negative and 4?5 stars as positive, skipping 3-star reviews.
[Amazon Polarity](https://huggingface.co/datasets/amazon_polarity) is an alternative
for a similar exercise, but these loaders do not use it.

The Day 13 BERT module uses the same review CSV and downloads its pretrained
model and tokenizer the first time it runs. The support-ticket categories are
weak labels generated from review keywords for a routing demonstration; they
are not a substitute for labeled support-ticket data.

### Gemini setup for Days 14, 17, and 19

Create a `.env` file in the project root (or copy `.env.example`) and add:

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-2.5-flash
# Optional, for Day 17 speech:
GEMINI_TTS_MODEL=gemini-2.5-flash-preview-tts
```

Keep the key private; `.env` is ignored by Git. Gemini requests require internet access and may incur charges. Your account must have access to the selected models. Day 14 reads the first 80 reviews from `data/Amazon_Fine_Food_Review/Reviews.csv` using the `Summary` and `Text` columns. Add `data/Store_Policy/product_policy.txt` to provide store information, or the script uses example information.

## Phase 1 - Customer churn (Days 1-5)

These days use the Telco customer dataset to estimate whether a customer may
leave. They progress from a baseline through model comparison, tuning, feature
engineering, and a neural network.

### Day 1 — First churn prediction

**In brief:** Train a simple Logistic Regression model as a starting point.

**What it does:** Fills missing values, prepares numeric and text customer
details, trains the model, and evaluates its predictions. The saved test
results are **73.81% accuracy**, **78.34% recall**, and **0.841 ROC-AUC**.

**Run:**

```powershell
python -m src.train
```

**Outputs:** `models\day1_churn_baseline.joblib` and
`reports\day1_baseline_metrics.csv`.

**Notebook:** `notebooks\RetailMind_Churn_Days_1_to_3.ipynb`.

### Day 2 — Compare churn models

**In brief:** Compare a Decision Tree, Random Forest, and SVM.

**What it does:** Uses cross-validation to choose a model, emphasizing recall
for customers who leave. The RBF SVM was selected; its test accuracy was
**74.38%**. The Random Forest reached **78.14%** accuracy but had lower
cross-validation recall.

**Run:**

```powershell
python -m src.model_comparison
```

**Outputs:** `models\day2_churn_champion.joblib` and
`reports\day2_model_comparison.csv`.

**Notebook:** `notebooks\RetailMind_Churn_Days_1_to_3.ipynb`.

### Day 3 — Tune the churn models

**In brief:** Try different model settings and measure whether more data
helps.

**What it does:** Tunes the Decision Tree, Random Forest, and SVM using
cross-validation. The tuned RBF SVM had **72.39% test accuracy** and
**80.48% test recall**. It was chosen for cross-validation recall, not for
having the highest accuracy.

**Run:**

```powershell
python -m src.hyperparameter_tuning
```

**Outputs:** `models\day3_churn_tuned.joblib`,
`reports\day3_cv_tuning_results.csv`, `reports\day3_test_metrics.csv`, and
the learning-curve files `reports\day3_learning_curve.csv` and
`reports\day3_learning_curve.png`.

**Notebook:** `notebooks\RetailMind_Churn_Days_1_to_4.ipynb`.

### Day 4 — Add customer features and select a model

**In brief:** Create extra details from customer data and train a
feature-selected Random Forest.

**What it does:** Adds useful features such as tenure groups and charge
relationships, then compares results with Day 3. The saved model reached
**77.36% test accuracy** and **62.30% recall**.

**Run:**

```powershell
python -m src.day4_ensemble
```

Run Day 3 first, or run the full Days 1–5 customer workflow described near
the end of this README.

**Outputs:** `models\day4_churn_champion.joblib`,
`reports\day4_ensemble_comparison.csv`, and
`reports\day4_vs_day3_comparison.csv`.

**Notebook:** `notebooks\RetailMind_Churn_Days_1_to_4.ipynb`.

### Day 5 — Keras ANN

**In brief:** Train a small neural network and compare it with Day 4.

**What it does:** Prepares customer data for a Keras ANN, stops training if
validation results stop improving, and compares both models on the same test
data. The ANN reached **79.42% accuracy**, compared with **77.36%** for Day 4.
However, its recall was **55.88%**, lower than Day 4's **62.30%**.

**Run Day 4 first, then run:**

```powershell
python -m src.day5_ann
```

**Outputs:** `models\day5_churn_ann.keras`,
`models\day5_churn_ann_preprocessing.json`, and
`reports\day5_ann_vs_classical.csv`.

**Notebook:** `notebooks\RetailMind_Churn_Day_5_ANN.ipynb`.

## Phase 2 - Product vision (Days 6-8)

These days use product pictures. The catalog label is `masterCategory`, a
broad category such as Apparel or Footwear.

### Day 6 — Train a CNN

**In brief:** Try a CNN on Fashion-MNIST, then train another CNN on catalog
photos.

**What it does:** Fashion-MNIST has ten clothing labels. The catalog model
predicts six broad `masterCategory` labels. Their saved test accuracies are
**91.42%** and **66.88%**, respectively; the scores use different datasets
and should not be compared as if they were the same test.

**Run:**

```powershell
python src\day6_cnn.py
```

The script trains both models. Training the full photo catalog can take a
long time, especially on a CPU (Central Processing Unit).

**Outputs:** Fashion-MNIST model `models\day6_fashion_mnist_prototype.keras`,
catalog model `models\day6_master_category_cnn.keras`, and the
metrics files `reports\day6_fashion_mnist_metrics.csv` and
`reports\day6_master_category_metrics.csv`. Confusion tables are also saved
for each model.

**Notebook:** `notebooks\RetailMind_Day_6_CNN_Image_Classification.ipynb`.

### Day 7 — Transfer learning with ResNet50

**In brief:** Reuse a ResNet50 model that learned general image features,
adapt it to the catalog categories, and compare it with Day 6.

**What it does:** First freezes ResNet50 and trains a new category-prediction
head. Then fine-tunes the top ResNet50 layers using a smaller learning rate.
The saved comparison report records **92.93%** Day 7 test accuracy and
**66.88%** for the Day 6 CNN on the same held-out catalog photos.

**Before running:** Train the Day 6 catalog model first so Day 7 can compare
against it.

**Run:**

```powershell
python src\day7_transfer_learning.py
```

To classify one photo with the saved Day 7 model:

```powershell
python src\day7_transfer_learning.py --classify data\Fashion_Product_Images_Small\images\15970.jpg
```

**Outputs:** `models\day7_master_category_resnet50.keras`,
`models\day7_master_category_class_names.json`, and
`reports\day7_transfer_learning_comparison.csv`.

**Notebook:** `notebooks\RetailMind_Day_7_Transfer_Learning.ipynb`.

### Day 8 — Explain a prediction with Grad-CAM

**In brief:** Highlight image regions that influenced the Day 7 classifier's
prediction.

**What it does:** Reuses the Day 7 ResNet50 model; it does not train a new
classifier and does not produce a new accuracy score. The heatmap is a visual
explanation, not proof that the prediction is correct.

**Run:**

```powershell
python src\day8_explainable_vision.py
```

This explains a few catalog photos by default. To choose a photo, pass its
path:

```powershell
python src\day8_explainable_vision.py data\Fashion_Product_Images_Small\images\15970.jpg
```

**Outputs:** PNG (Portable Network Graphics) overlays in `reports\day8_gradcam\`.

**Notebook:** `notebooks\RetailMind_Day_8_Explainable_Vision.ipynb`.

## Phase 3 - Demand forecasting (Days 9-10)

### Day 9 — LSTM demand forecasting

**In brief:** Use recent daily sales to estimate the next day's demand for a
store or a store/product combination.

**What it does:** Loads Store Item Demand Forecasting, combines duplicate
daily records, fills missing dates, and uses the previous 28 days to predict
the next day. The trained Store Item Demand model covers **500 store-item
series** and was evaluated on **183,000 test windows** from
**2016-12-31 through 2017-12-31**. Its test **MAE is 6.70 sales** and its
test **RMSE is 8.83 sales**; lower values mean predictions are closer to
actual sales. The model trained for 6 epochs.

**Run:**

```powershell
python src\day9_demand_forecasting.py
```

**Outputs:** `models\day9_demand_forecaster.keras`,
`reports\day9_demand_forecast_metrics.csv` (including the test scores),
`reports\day9_demand_test_predictions.csv`,
`reports\day9_demand_next_day_forecast.csv`, and
`reports\day9_demand_forecast.svg` (actual versus predicted sales).

**Notebook:** `notebooks\RetailMind_Day_9_Demand_Forecasting.ipynb`.

### Day 10 — Seq2Seq forecasting with attention

**In brief:** Use the previous 28 days to forecast the next 7 days.

**What it does:** Encodes a short sales history, decodes a 7-day forecast,
and applies attention so each forecast day can use information from the
history. To keep the run manageable, training uses up to 24 representative
store or store-item series, a small 16-unit LSTM, and at most 5 epochs.
On the current Store Item Demand run, the 7-day test results were **MAE
8.72** and **RMSE 11.57 sales** across **8,640 test windows**. On the same
windows, the Day 9 model had **6.62 one-day MAE**, while Day 10 had **9.11
one-day MAE**; lower error is better. Day 10 is a compact multi-day
experiment, and its current one-day result is worse than the Day 9 baseline.
The run also saves an attention heatmap.

Train Day 9 first so its saved model is available for the one-day comparison.

**Run:**

```powershell
python src\day10_seq2seq_attention.py
```

Optionally specify the sales CSV:

```powershell
python src\day10_seq2seq_attention.py --data data\Store_Item_Demand_Forecasting\train.csv
```

**Outputs:** `models\day10_seq2seq_attention.keras`,
`reports\day10_forecast_metrics.csv`, `reports\day10_test_predictions.csv`,
`reports\day10_next_7_days.csv`, and attention weights in
`reports\day10_attention_weights.csv` with a visualization at
`reports\day10_attention.svg`.

**Notebook:** `notebooks\RetailMind_Day_10_Seq2Seq_Attention.ipynb`.

## Phase 4 - Synthetic image augmentation (Day 11)

### Day 11 — VAE image augmentation

**In brief:** Train a convolutional VAE on the training split of the rare
`Free Items` class. Its largest article subtype, `Free Gifts`, provides a
subset for learning a generator.

**What it does:** Day 6's saved confusion matrix shows zero correct
predictions for `Free Items` and `Sporting Goods`; the catalog has 105
`Free Items` images versus thousands for the common categories. The VAE
trains only on the `Free Gifts` subset of the training split, keeping the
classifier's validation and test images out of generator training.

Generate candidate samples:

```powershell
python src\day11_vae_augmentation.py --generate
```

Inspect `reports\day11_vae_candidates.png` for realism and diversity. Copy
only realistic candidate JPEGs (Joint Photographic Experts Group images) into
`data\Fashion_Product_Images_Small\day11_synthetic_free_items\approved\`.
Then fine-tune the saved Day 7 classifier and compare per-class results on
the unchanged Day 6 test split:

```powershell
python src\day11_vae_augmentation.py --evaluate
```

The generated candidates were visibly blurry and lacked realistic product
detail, so none were approved. The classifier comparison was therefore not
run; no fairness or accuracy lift is claimed. The script will not train with
unreviewed candidates. It saves VAE training history and candidate diversity;
baseline/augmented confusion matrices, per-class accuracy, and the augmented
classifier are produced only after approved images are supplied. Synthetic
images should not be treated as real customer or product diversity.

**Notebook:** `notebooks\RetailMind_Day_11_VAE_Augmentation.ipynb`. The notebook loads the saved training history, candidate-quality report, and contact sheet. Its report-review cells do not retrain the model; fresh training requires TensorFlow.

## Phase 5 - Text intelligence (Days 12-13)

These days use BERT and a TF-IDF baseline to analyze review sentiment and
explore support-ticket routing.

### Day 12 — Classical sentiment baseline

**In brief:** Clean review text, represent it with TF-IDF, and classify it
as positive or negative with Logistic Regression.

**What it does:** Uses NLTK to lowercase and tokenize reviews, removes
English stopwords while retaining negation terms, and trains a classical
sentiment model. It reports held-out accuracy and precision/recall, and
exports the terms with the strongest positive and negative model weights.
The default balanced sample is capped at 3,000 reviews per class. On the
provided Amazon Polarity training CSV, the saved 80/20 split reached
**87.33% accuracy**.

Download or prepare a review CSV with labels and review text. Install the
NLTK stopwords once:

```powershell
python -c "import nltk; nltk.download('stopwords')"
```

**Run:**

```powershell
python src\day12_review_sentiment.py
```

For a different CSV path or sample size:

```powershell
python src\day12_review_sentiment.py --data path\to\reviews.csv --max-per-class 3000
```

**Outputs:** `models\day12_review_sentiment.joblib`,
`reports\day12_review_metrics.csv`, and
`reports\day12_informative_terms.csv`. The module also provides
`predict_reviews()` for scoring new review text after training.

**Notebook:** `notebooks\RetailMind_Day_12_Review_Sentiment.ipynb`.

### Day 13 — Fine-tune a Transformers text classifier

**In brief:** Fine-tune a pretrained DistilBERT model for review sentiment
and a second classifier for review-derived support-ticket categories.

**What it does:** Loads the saved Day 12 notebook model and fine-tunes DistilBERT
on the same train/test split without retraining TF-IDF. The comparison reports macro-F1 lift, training
time, and average batched prediction time per review. Inspect per-class
precision, recall, and F1 before deciding whether the gain justifies the cost.
Ticket categories come from keyword rules, so their scores describe a
weak-label demonstration, not a real support-ticket evaluation.

Run the Day 12 notebook once to save its model and split, then train both Day 13 models:

```powershell
python src\day13_bert_text_intelligence.py
```

The default model is `distilbert-base-uncased`, trained for one epoch. Use
`--epochs` to adjust training. The first run downloads the pretrained weights
from the Hugging Face Hub.

**Outputs:** `models\day13_bert_sentiment\`,
`models\day13_bert_ticket_router\`, `reports\day13_bert_metrics.csv`,
`reports\day13_ticket_routing_metrics.csv`, and
`reports\day13_classical_metrics.csv`, and `reports\day13_bert_comparison.csv`.
The review pipeline's `predict_reviews(text)` uses BERT by default after training.
Pass the Day 12 model path explicitly to use the classical model. Use
`route_support_ticket(text)` from `src.day13_bert_text_intelligence` for routing.

**Notebook:** `notebooks\RetailMind_Day_13_BERT_Text_Intelligence.ipynb`. The notebook runs the benchmark, shows the per-class results, and tries both trained models.

## Phase 6 - Generative AI (Days 14-17)

For Days 14 and 17, follow the [Gemini setup](#gemini-setup-for-days-14-17-and-19)
before running the examples. Days 15 and 16 use Stable Diffusion instead.

These days use Gemini for customer assistance and product search, and Stable
Diffusion to generate marketing images and product variations for a short video.

### Day 14 ? Gemini review summaries and support

Day 14 summarizes the first 80 Amazon reviews and asks two sample support questions using the store information. It saves the summary in `reports/day14_review_summaries.json`.

```powershell
python src/day14_llm_assistant.py
```

Set your Gemini key in `.env` first. You can also run all cells in `notebooks/RetailMind_Day_14_LLM_Assistant.ipynb`.

### Day 15 ? Marketing image

Day 15 uses Stable Diffusion to create a tote-bag marketing image from a prompt. Change the prompt in `src/day15_marketing_imagery.py` to describe another image.

```powershell
python src/day15_marketing_imagery.py
```

The image is saved as `reports/day15_marketing/tote.png`. The first run downloads the model; generation can be slow on a CPU. The notebook is `notebooks/RetailMind_Day_15_Marketing_Imagery.ipynb`.

### Day 16 ? Image variations and video

Day 16 reads `data/Fashion_Product_Images_Small/images/15970.jpg`, creates two variations with Stable Diffusion, and combines them into a short video. Change the image path or prompt in the script to use a different product.

```powershell
python src/day16_image_variations_video.py
```

The images and `promo_clip.mp4` are saved in `reports/day16_variations/`. The first run downloads the model and may take a long time on a CPU. The notebook is `notebooks/RetailMind_Day_16_Image_Variations_Video.ipynb`.

### Day 17 ? Gemini product search and voice

Day 17 sends a sample of 10 catalog photos to Gemini, asks it to find products matching a text description, and compares products with the first photo. A separate Gemini text-to-speech model creates a sample spoken reply in `reports/day17_voice_reply.wav`. This is a small demonstration, not a search of the full catalog.

```powershell
python src/day17_voice_multimodal_search.py
```

Set your Gemini key in `.env` first. You can change the query and spoken text in the script. The notebook is `notebooks/RetailMind_Day_17_Voice_Multimodal_Search.ipynb`. These requests send product photos to Gemini and may incur API (Application Programming Interface) charges.

## Phase 7 - Retrieval-augmented support (Days 18-19)

These days index product and policy passages for semantic search and use the
retrieved passages to ground a Gemini support assistant.

### Day 18 - Build a searchable knowledge base

Day 18 reads up to the first 200 products from
`data/Fashion_Product_Images_Small/styles.csv` and a store policy from
`data/Store_Policy/product_policy.txt`. If the policy file is absent, it uses the supplied
`data/Store_Policy/day18_example_policy.txt`; that example is not a real store policy.
It splits the text into overlapping passages, embeds them with
`all-MiniLM-L6-v2`, and stores them in a persistent ChromaDB collection.
The first run downloads the embedding model. It also prints results for two
sample searches.

```powershell
python src/day18_rag_knowledge_base.py
```

The database is saved in `models/day18_chroma/`. Collection names contain a
content fingerprint, so changing the input can create another collection.
The notebook is `notebooks/RetailMind_Day_18_RAG_Knowledge_Base.ipynb`.

### Day 19 - Answer questions using retrieved passages

Run Day 18 first and set `GEMINI_API_KEY` in `.env` as described above.
Day 19 embeds each question, retrieves up to three passages from the Day 18
collection, and sends them to Gemini with instructions to cite passages and
say when the answer is unknown. It prints the answer and supporting passages
for three example questions. The catalog is only a sample, and generated
answers and citations should be checked against the displayed passages.

```powershell
python src/day19_rag_assistant.py
```

If the database contains multiple Day 18 collections, set
`DAY18_COLLECTION` in `.env` to the desired collection name printed by
Day 18. The Gemini request sends the question and retrieved passages to the
API, requires internet access, and may incur charges. The notebook is
`notebooks/RetailMind_Day_19_RAG_Assistant.ipynb`.

## Phase 8 - Advanced RAG and retail agents (Days 20-22)

The portal presents these increments under **D34**, **D35**, and **D36**, respectively.
Each notebook contains its own implementation and does not import the matching
Python script. Run either the notebook or the script; they do not need one
another. All three use the Day 18 knowledge base and the dependencies in
`requirements.txt`.

### Day 20 - Hybrid retrieval and evaluation (portal D34)

Day 20 combines BM25 keyword search and vector search with reciprocal-rank
fusion, then reranks candidate passages with a cross-encoder. It uses the
Day 18 Chroma collection and Gemini to answer questions from those passages.

First run Day 18, install the requirements, and set `GEMINI_API_KEY` in
`.env`. If more than one Day 18 collection exists, also set
`DAY18_COLLECTION` to the desired collection name. The embedding and
cross-encoder models download on first use.

Run the script:

```powershell
python src/day20_advanced_rag.py --question "What is the return policy?"
python src/day20_advanced_rag.py --evaluate
```

Or run `notebooks/RetailMind_Day_20_Advanced_RAG.ipynb` from the project root
or notebooks folder. Its evaluation cell is commented out by default; enable
it to run the comparison.

The evaluation compares Day 19 vector retrieval with Day 20 on the same
questions, using RAGAS faithfulness and answer relevance. Results are saved
under `reports/day20_evaluation/`. The questions in
`data/Store_Policy/day20_evaluation.json` refer to the supplied example policy; update them
if the index uses a different policy. The comparison has not yet been run,
so there are no measured scores or selected best configuration. Gemini calls
and model downloads require internet access; API calls may incur charges.

### Day 21 - Order and product tools (portal D35)

Day 21 uses LangChain tools and Gemini function calling to look up historical
invoices and products, and to answer knowledge-base questions using Day 20
retrieval. It can call more than one tool for a question and reports missing
results. The Online Retail II dataset contains historical transactions, not
live inventory or shipping status, so those details cannot be determined.

Download [Online Retail II from UCI](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
as an XLSX workbook, set `GEMINI_API_KEY` in `.env`, and build the Day 18 index.
For Excel files, the loader reads all sheets. Run the script with your path:

```powershell
python src/day21_retail_agent.py --data data/Online_Retail_II/online_retail_II.xlsx --question "Find invoice 489434 and look up WHITE HANGING HEART"
```

Or run `notebooks/RetailMind_Day_21_Retail_Agent.ipynb` independently; set
`data_path` in its setup cell to your downloaded file. The notebook embeds the
retrieval and agent code. Requests send the question and tool results to
Gemini and may incur charges. The tools are a demonstration; use real customer
data only with suitable authentication and authorization.

### Day 22 - Multi-agent orchestration (portal D36)

Day 22 uses a LangGraph supervisor and shared state to route requests to support,
order and inventory specialists. It reuses the Day 20 retrieval and Day 21
transaction tools, and limits routing steps. Install requirements, build the
Day 18 index, provide the Online Retail II dataset and set `GEMINI_API_KEY`.
The historical dataset does not contain live inventory or delivery status.

```powershell
python src/day22_multi_agent.py --data data/Online_Retail_II/online_retail_II.xlsx --question "Find invoice 489434 and look up WHITE HANGING HEART"
```

Alternatively run `notebooks/RetailMind_Day_22_Multi_Agent.ipynb` independently
and set `data_path` to your dataset. Both approaches call Gemini and may incur
charges. The multi-agent workflow has not been evaluated on real support cases.

## Run the full customer-churn workflow

This command runs **Days 1–5 only**. It does not run the product-photo or
demand-forecasting projects.

```powershell
python -m src.run_pipeline
```

If the Telco CSV is somewhere else, provide its path:

```powershell
python -m src.run_pipeline --data path\to\Telco-Customer-Churn.csv
```

To check the saved Day 4 model, run `python -m src.evaluate`. For code-based
predictions, use `src.predict.predict(customer_data)` after training Day 4.

## Simple terms

- **Accuracy:** how often a model's predictions were correct.
- **Recall:** of the customers who actually left, how many the model found.
- **MAE and RMSE:** measures of how far demand forecasts are from actual
  sales; lower values are better.
- **Grad-CAM:** a heatmap showing which image regions influenced a
  classification prediction.

Datasets and trained models are kept off GitHub. Check dataset permissions
before sharing downloaded data.
