
# Kumparan Assessment Test

This is an assessment test for Kumparan.  
A Text Classification Model

**NOTES** : It's my first time using Pytorch, this task give me a will to learn. So, why not ? :D

**NOTES** : I don't use kumparanian library because it's still lacking of support for Torch model (AFAIK), for example the LabelEncoder and Vectorizer must use scikit-learn and Pytorch model cannot be save as .pickle (it can be work if the model classes is on the same script though)

```bash
    if not isinstance(label_encoder, LabelEncoder):
        raise TypeError(
            "Label encoder should be an instance of sklearn.preprocessing.LabelEncoder"
        )

    if model_extension in [".pickle", ".pkl"]:
        if not isinstance(preprocessor, TfidfVectorizer):
            raise TypeError(
                "Vectorizer should be an instance of sklearn.feature_extraction.text.TfidfVectorizer"
            )
```
Please tell me if my understanding is wrong, it will help me growth :D

# Requirements
- Python 3.11
- A Device of course :D

# Specification
For this challenge, I use Macbook Pro M1 with 8GB RAM and 512GB Storage.

This script run on CPU only

# Library
```
kumparanian==1.2.1
torch==2.9.1
polars==1.36.1
```

# Installation
Clone the project

```bash
  git clone https://github.com/kylzer/kumparan_test.git
```

Go to the project directory

```bash
  cd kumparan_test
```

Install the Library

```bash
  pip install -r requirements.txt
```

# Usage
Run the script
```
python3.10 model.py
```
**NOTES**: You must train the model first to generate model.pickle and vectorizer_label_encoder.json
**NOTES**: All steps (whole code) estimated finish in around 1197 seconds (19 minutes 57 seconds)
# Technical Step
## Preprocessing Dataset
1. Load the data.csv using polars
2. Drop unnecessary column "article_id"
3. Put feature and label into separate variable
4. Encode label into number and save the mapping into .json
5. Clean feature 
    - Lowering case
    - Remove number 
    - Remove link 
    - Convert punctuation into whitespace 
    - Remove trailing/multi whitespace
6. Build Vocabulary and save the mapping into .json
7. Convert feature into token
8. Padding the feature
9. Split into train, test, and validation
10. Convert all (train, test, and validation) the feature and label into tensor
10. Create (train, test, and validation) the dataset into TensorDataset

## Model Architecture
1. First layer to embed the tensor with Embedding layer
2. Add LSTM layer to do sequences (with Bidirectional Enabled)
3. Add ReLU activation
4. Do Average Pooling every timesteps
5. Add Dropout layer to reduce overfitting
6. Output layer to get the prediction

## Prediction Step
1. Do the SAME step as dataset cleaning process for the feature
    - Lowering case
    - Remove number
    - Remove link
    - Convert punctuation into whitespace 
    - Remove trailing/multi whitespace
2. Convert feature into token with mapping using saved vocab
3. Padding the feature to make it same length as trained dataset use
4. Get the label by mapping the model output using saved label

# Technical Specification
- Using Bidirectional-LSTM (BiLSTM) because better for contextual than LSTM [source](https://medium.com/@souro400.nath/why-is-bilstm-better-than-lstm-a7eb0090c1e4)
- Using standard Loss Function for multi-label (CrossEntropyLoss)
- Using Adam Optimzer, because it's overall better in general usage other than SGD or RMSProp
- Using Polars instead Pandas for performance purpose [source](https://towardsdatascience.com/polars-vs-pandas-an-independent-speed-comparison/)
- Build Vocabulary based on sorted frequency word [source](https://gianfrancoconti.com/2025/04/14/zipfs-law-and-what-it-means-for-vocabulary-teaching-in-isla/)
- Using BiLSTM to more "memory" long lasting while training (reduce lost context)
- Use 30000 saved Vocabulary based on this website [source](https://wordcounter.io/blog/how-many-words-does-the-average-person-know#:~:text=Most%20adult%20native%20test%2Dtakers,years%20know%20about%205%2C000%20words.)
- Use maximum token length 300 (for performance purpose)
- Use 128 Hidden Dimensions for LSTM
- Use 128 Dimensions for Embedding for low dataset (30000+) row [source](https://milvus.io/ai-quick-reference/how-do-i-choose-the-right-dimensionality-for-my-vector-embeddings)

### Splitting Dataset
- Split size
  - Train: 80%
  - Test: 10%
  - Validation: 10%
- Based on source, decide to use 80/10/10 for train, test, validation
  [source](https://www.v7labs.com/blog/train-validation-test-set).
- Stratified splitting is used instead of random splitting to ensure class
  label balance across all datasets (train, test, validation), based on this
  [source](https://medium.com/data-science-365/random-vs-stratified-splits-5d3d528d445b).

# Helper Source
## LLM Usage
- Mostly for doing some Refactor to make the code cleaner and neater.
- While doing refactor, sometimes LLM give advice for exploration (not all good, but for somethink to think about is good enough)
- Help me to find a suitable Hyperparameter

## Kaggle
- Help me to find a different way to do modelling
- Help me to train with Pytorch (it's my first time to use Pytorch tbh)

# Correctness Method
- I just do eval with the Test Dataset (splitted from the same dataset distribution)
- Use classification report from Sklearn (scikit-learn)

# Room for Improvement
- Maybe use attention layer to makes context more "understandable"
- Using another algorithm beside BiLSTM, maybe CNN, XGBoost, Transformer (if possible), or a simple ones like SVM with kernel tricks
- Transfer Learning if use pre-trained model allowed
- Do Cross Validation
- For Traditional Machine Learning, maybe use GridSearch or RandomSearch
- Decision Tree or Random Forest it's worth to try I guess
