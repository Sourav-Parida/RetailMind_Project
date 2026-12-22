# RetailMind AI

RetailMind is a learning project exploring machine learning and AI for retail.

## Daily progress

### Customer churn

- **Day 1:** Built a logistic regression churn baseline.  
  Preprocessed customer data and evaluated churn predictions.
- **Day 2:** Compared decision tree, random forest, and SVM models.  
  Used cross-validation recall to select the SVM.
- **Day 3:** Tuned the churn models.  
  Used grid search and cross-validation to select model settings.
- **Day 4:** Added customer features and trained a random forest.  
  Selected the top 30 transformed features for training.
- **Day 5:** Trained a neural network for churn prediction.  
  Compared a Keras ANN with the Day 4 random forest.

### Product vision

- **Day 6:** Classified clothing and product images with CNNs.  
  Trained separate models on Fashion-MNIST and catalog photos.
- **Day 7:** Applied ResNet50 transfer learning to product classification.  
  Fine-tuned pretrained layers on catalog categories.
- **Day 8:** Used Grad-CAM to explain image predictions.  
  Generated heatmaps highlighting influential image regions.

### Demand forecasting

- **Day 9:** Predicted next-day sales with an LSTM.  
  Used the previous 28 days of sales as input.
- **Day 10:** Forecast seven days of sales with attention.  
  Used a sequence-to-sequence LSTM and 28-day sales histories.

### Generative and text AI

- **Day 11:** Generated candidate product images with a VAE.  
  Trained on a subset of the underrepresented Free Items category.
- **Day 12:** Classified review sentiment with TF-IDF and logistic regression.  
  Used NLTK to preprocess reviews and identify informative terms.
- **Day 13:** Fine-tuned DistilBERT for sentiment and ticket routing.  
  Trained separate classifiers using reviews and keyword-derived labels.
- **Day 14:** Used Gemini for review summaries and customer support.  
  Summarized reviews and answered questions using store information.
- **Day 15:** Generated a marketing image with Stable Diffusion.  
  Used a text prompt to create a product advertisement.
- **Day 16:** Created product image variations and a short video.  
  Used Stable Diffusion to generate variations from a product photo.
- **Day 17:** Generated spoken responses with text-to-speech.  
  Used a Gemini TTS model to convert text into audio.
- **Day 18:** Built a searchable product and policy knowledge base.  
  Embedded text passages and stored them in ChromaDB for semantic search.

## Getting started

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Open the available notebooks in `notebooks/` and follow their setup cells. Some examples require external datasets, pretrained models, or a Gemini API key in a local `.env` file. Keep API keys private.

Datasets include [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), [Fashion Product Images Small](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small), [Store Item Demand Forecasting](https://www.kaggle.com/competitions/demand-forecasting-kernels-only), and [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews).
