"""
Kumparan's Model Interface

This is an interface file to implement your model.

You must implement `train` method and `predict` method.

`train` is a method to train your model. You can read
training data, preprocess and perform the training inside
this method.

`predict` is a method to run the prediction using your
trained model. This method depends on the task that you
are solving, please read the instruction that sent by
the Kumparan team for what is the input and the output
of the method.

In this interface, we implement `save` method to helps you
save your trained model. You may not edit this directly.

You can add more initialization parameter and define
new methods to the Model class.

Usage:
Install `kumparanian` first:

    pip install kumparanian

Run

    python model.py

It will run the training and save your trained model to
file `model.pickle`.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

import polars as pl
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

import re
import os
import json
import time

import pickle

class PreprocessingDataset:
    def __init__(self, csv_path, vocab_size, max_len, pad_token, unk_token):
        self.csv_path = csv_path
        self.vocab_size = vocab_size
        self.max_length_token = max_len
        self.pad_token = pad_token
        self.unk_token = unk_token
        self.vocab = None
        self.X = None
        self.y = None
        self.ids_label_map = None

    def _label_to_ids(self, data):
        labels = sorted(data.unique().to_list())
        return {label: idx for idx, label in enumerate(labels)}
    
    def _ids_to_label(self, data):
        labels = sorted(data.unique().to_list())
        return {idx: label for idx, label in enumerate(labels)}

    def _content_cleaning(self, data):
        return (
            data
            .str.to_lowercase()
            .str.replace_all(r"http\S+", "")
            .str.replace_all(r"[^a-z\s]", " ")
            .str.replace_all(r"\s+", " ")
            .str.strip_chars()
        )

    def _build_vocab(self, data):
        vocab = {
            self.pad_token: 0,
            self.unk_token: 1,
        }

        word_freq = {}
        for content in data:
            for word in content.split():
                if word in word_freq:
                    word_freq[word] += 1
                else:
                    word_freq[word] = 1
        
        sorted_wordsFreq = sorted(
            word_freq.items(),
            key=lambda item: item[1],
            reverse=True
        )

        for word, _ in sorted_wordsFreq:
            if len(vocab) >= self.vocab_size:
                break
            vocab[word] = len(vocab)
        
        return vocab

    def _content_to_ids(self, data):
        unk_id = self.vocab[self.unk_token]
        return [
            [
                self.vocab.get(word, unk_id) for word in content.split()
            ] 
            for content in data
        ]


    def _content_padding(self, tokens):
        pad_id = self.vocab[self.pad_token]
        padded_token = []
        for token in tokens:
            if len(token) >= self.max_length_token:
                padded_token.append(token[:self.max_length_token])
            else:
                padded_token.append(token + [pad_id] * (self.max_length_token - len(token)))
        
        return padded_token
    
    def _convert_to_tensor(self, train, test, validation):
        X_train, y_train = train
        X_test, y_test = test
        X_valid, y_valid = validation

        X_train_tensor = torch.tensor(X_train, dtype=torch.long)
        y_train_tensor = torch.tensor(y_train, dtype=torch.long)

        X_test_tensor = torch.tensor(X_test, dtype=torch.long)
        y_test_tensor = torch.tensor(y_test, dtype=torch.long)

        X_valid_tensor = torch.tensor(X_valid, dtype=torch.long)
        y_valid_tensor = torch.tensor(y_valid, dtype=torch.long)

        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
        valid_dataset = TensorDataset(X_valid_tensor, y_valid_tensor)

        return train_dataset, test_dataset, valid_dataset

    def _split_dataset(self, padded_tokens, label):
        X_train, X_temp, y_train, y_temp = train_test_split(
            padded_tokens,
            label,
            train_size=0.7,
            random_state=42,
            stratify=label
        )

        X_test, X_valid, y_test, y_valid = train_test_split(
            X_temp,
            y_temp,
            train_size=0.5,
            stratify=y_temp
        )

        train, test, validation = self._convert_to_tensor((X_train, y_train), (X_test, y_test), (X_valid, y_valid))
        return train, test, validation

    def process(self):
        print("Read CSV")
        data = pl.read_csv(self.csv_path)
        data = data.drop("article_id")

        print("Separate Feature and Class")
        self.X = data['article_content']
        self.y = data['article_topic']

        print("Encode Label")
        labels_map = self._label_to_ids(self.y)
        self.ids_label_map = self._ids_to_label(self.y)
        self.y = self.y.replace_strict(labels_map)

        print("Content Cleaning")
        self.X = self._content_cleaning(self.X)

        print("Build Vocab")
        self.vocab = self._build_vocab(self.X)
        
        print("Generate Mapping")
        ids_token = self._content_to_ids(self.X)
        
        print("Padding")
        padded_token = self._content_padding(ids_token)
        
        print("Split & Convert Dataset into Tensor")
        train_dataset, test_dataset, validation_dataset = self._split_dataset(padded_token, self.y)

        print("Make it into Torch DataLoader")
        train = DataLoader(train_dataset, batch_size=64, num_workers=2, shuffle=True)
        test = DataLoader(test_dataset, batch_size=64, num_workers=2, shuffle=True)
        validation = DataLoader(validation_dataset, batch_size=64, num_workers=2, shuffle=True)

        return train, test, validation

class PreprocessInput:
    def __init__(self, input, max_len, vocab, pad_token, unk_token):
        self.input = input
        self.vocab = vocab
        self.max_length_token = max_len
        self.pad_token = pad_token
        self.unk_token = unk_token

    def _clean_sentence(self, text):
        text = text.lower()
        text = re.sub(r"http\S+", "", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        text = re.sub(r"\s+", " ", text)
        text = text.strip()
        return text

    def _text_to_ids(self, text):
        unk_id = self.vocab[self.unk_token]
        return [self.vocab.get(word, unk_id) for word in text.split()] 

    def _text_padding(self, token):
        pad_id = self.vocab[self.pad_token]
        if len(token) >= self.max_length_token:
            return token[:self.max_length_token]
        else:
            return token + [pad_id] * (self.max_length_token - len(token))
    
    def process(self):
        print("Text Cleaning")
        clean_input = self._clean_sentence(self.input)

        print("Text Mapping")
        ids_input = self._text_to_ids(clean_input)

        print("Text Padding")
        padded_input = self._text_padding(ids_input)

        return padded_input

class ModelNetwork(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes, dropout):
        super().__init__()

        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embed_dim)
        self.lstm = nn.LSTM(input_size=embed_dim, hidden_size=hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.output = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        x, _ = self.lstm(x)
        x = self.relu(x)
        x = x.mean(dim=1)
        x = self.dropout(x)
        x = self.output(x)

        return x

class Model:

    def __init__(self, csv_path):
        """
        You can add more parameter here to initialize your model
        """
        self.csv_path = csv_path
        self.vocab_size = 30000
        self.max_length_token = 512
        self.padding_token = "<PAD>"
        self.unknown_token = "<UNK>"
        self.preprocessing = PreprocessingDataset(
            self.csv_path, 
            self.vocab_size, 
            self.max_length_token, 
            self.padding_token,
            self.unknown_token
            )
        self.saved_model = None

    def train(self, epochs, learning_rate, weight_decay):
        """
        NOTE: Implement your training procedure in this method.
        """
        try:
            train_loader, test_loader, valid_loader = self.preprocessing.process()
            num_classes = len(self.preprocessing.ids_label_map)
            classes = [val for val in self.preprocessing.ids_label_map.values()]

            model = ModelNetwork(
                vocab_size=len(self.preprocessing.vocab),
                embed_dim=256,
                hidden_dim=256,
                num_classes=num_classes,
                dropout=0.3
            )

            loss = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

            start_train = time.time()
            print("======================================="*2)
            for epoch in range(epochs):
                start_epoch = time.time()
                
                model.train()
                train_loss = 0.0
                train_correct = 0
                train_total = 0

                for X, y in train_loader:
                    optimizer.zero_grad()
                    outputs = model.forward(X)
                    loss_train = loss(outputs,y)

                    loss_train.backward()
                    optimizer.step()

                    train_loss += loss_train.item()
                    _, predicted = torch.max(outputs.data, 1)
                    train_total += y.size(0)
                    train_correct += (predicted == y).sum().item()

                average_train_loss = train_loss / len(train_loader)
                train_accuracy = 100 * train_correct / train_total

                model.eval()
                validation_loss = 0.0
                validation_correct = 0
                validation_total = 0

                with torch.no_grad():
                    for X, y in valid_loader:
                        outputs = model.forward(X)
                        loss_validation = loss(outputs, y)

                        validation_loss += loss_validation.item()
                        _, predicted = torch.max(outputs.data, 1)
                        validation_total += y.size(0)
                        validation_correct += (predicted == y).sum().item()
                    
                    average_validation_loss = validation_loss / len(valid_loader)
                    validation_accuracy = 100 * validation_correct / validation_total
                
                print(f'Epoch [{epoch+1}/{epochs}]')
                print(f'Train Loss: {average_train_loss:.4f}, Train Acc: {train_accuracy:.2f}%')
                print(f'Val Loss: {average_validation_loss:.4f}, Val Acc: {validation_accuracy:.2f}%')
                print(f"Time per Epoch: {time.time()-start_epoch}")
                print("======================================="*2)
                
            print(f"Training Completed in {time.time()-start_train}")

            self.eval_test(model, loss, test_loader, classes)
            self.saved_model = model
            return "Creating Model Success"
        except Exception as e:
            return f"Creating Model Error with Error: {str(e)}"
    
    def eval_test(self, model, loss, test_loader, classes):
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0

        predicted_accumulate = []
        ground_label_accumulate = []

        with torch.no_grad():
            for X, y in test_loader:
                outputs = model.forward(X)
                loss_test = loss(outputs, y)
                
                test_loss += loss_test.item()
                _, predicted = torch.max(outputs.data, 1)
                test_total += y.size(0)
                test_correct += (predicted == y).sum().item()

                predicted_accumulate.extend(predicted.cpu().numpy())
                ground_label_accumulate.extend(y.cpu().numpy())
        
        average_test_loss = test_loss / len(test_loader)
        test_accuracy = 100 * test_correct / test_total
        print(f"Test Loss: {average_test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%")

        print("======================================="*2)
        print("TEST CLASSIFICATION REPORT")
        print(classification_report(ground_label_accumulate, predicted_accumulate, target_names=classes, zero_division=0))
        print("======================================="*2)
        
    def predict(self, input):
        """
        NOTE: Implement your predict procedure in this method.
        """
        model_path = "model.pickle"
        vectorizer_label_path = "vectorizer_label_encoder.json"
        model = None

        try:
            if not (os.path.exists(model_path) and os.path.exists(vectorizer_label_path)):
                return "Please train the model first..."
            
            with open(model_path, "rb") as f:
                model = pickle.load(f)
            
            with open(vectorizer_label_path, "r") as f:
                preprocessor = json.load(f)
            print("======================================="*2)
            print("Processing Prediction")
            print("======================================="*2)
            vectorizer = preprocessor['vectorizer']
            label_encoder = preprocessor['label_encoder']
            
            preprocessor = PreprocessInput(
                input=input,
                max_len=self.max_length_token,
                vocab=vectorizer,
                pad_token=self.padding_token,
                unk_token=self.unknown_token
            )
            preprocess_input = preprocessor.process()
            input_tensor = torch.tensor([preprocess_input], dtype=torch.long)

            model.eval()
            start_predict = time.time()
            with torch.no_grad():
                logits = model.forward(input_tensor)
            print(f"Prediction Completed in {time.time()-start_predict}")
            class_id = logits.argmax(dim=1).item()
            return label_encoder[str(class_id)] 
        except Exception as e:
            return f"Inference Error with error: {str(e)}"

    def save(self):
        """
        Save trained model to model.pickle file.
        """
        try:
            with open("model.pickle", "wb") as f:
                pickle.dump(self.saved_model, f)
                print("Model Saved!")
            
            tokenizer_label = {
                "label_encoder":self.preprocessing.ids_label_map,
                "vectorizer":self.preprocessing.vocab
            }
            with open("vectorizer_label_encoder.json", "w", encoding="utf-8") as f:
                json.dump(tokenizer_label, f, indent=2)
                print("Vectorizer & Label Encoder Saved!")

        except Exception as e:
            print(f"Error when saving Model/Label/Vectorizer: {str(e)}")


if __name__ == '__main__':
    # NOTE: Edit this if you add more initialization parameter
    start = time.time()
    csv_path = "./data.csv"
    model = Model(csv_path=csv_path)

    # Train your model
    print("Train Data!")
    model.train(epochs=10, learning_rate=1e-3, weight_decay=1e-5)

    # Save your trained model to model.pickle
    model.save()

    print("Prediction Testing")
    res = model.predict(
        """
        Selama semester I-2017, PT Agung Podomoro Land Tbk (APLN) berhasil mencatatkan pendapatan usaha sebesar Rp 3,93 triliun. Angka tersebut mengalami peningkatan sebanyak 34,75 persen dibandingkan periode yang sama tahun lalu yang hanya mencapai Rp 2,9 triliun. Wakil Direktur Utama PT Podomoro Land Tbk, Indra W Antono, mengungkapkan jumlah pendapatan yang diraih perseroan meningkat disebabkan perseroan telah berhasil menjual lahan seluas 216 hektare di kawasan Industri di Karawang, Jawa Barat kepada China Fortune Land Development (CFLD). Nilai penjualan mencapai Rp 1,38 triliun. "Total penjualan itu sudah dibukukan pada Juni lalu," jelas Indra saat melakukan public expose dalam acara Public Expose Marathon di Kantor Bursa Efek Indonesia (BEI) di kawasan SCBD, Sudirman, Jakarta, Senin (7/8). Sementara itu, ia juga menjelaskan bila kontribusi penjualan strata (properti) masih mendominasi sebesar 79 persen. Sedangkan sisanya berasal dari pendapatan berulang yaitu 21 persen. "Di mana sewa dan mal sebesar 13 persen, dan dari hotel sebesar 8 persen," tuturnya. Ia menambahkan, kontribusi terbesar untuk penjualan properti berasal dari proyek Pakubuwono Spring yang diikuti oleh Podomoro City Deli Medan dan Podomoro Golf View. Sedangkan, untuk kontribusi terbesar pendapatan berulang berasal dari Sofitel Bali Nusa Dua Beach Resort yang diikuti oleh Central Park Mall dan Emporium Pluit Mall. Selain itu, perseroan juga telah membukukan penjualan pemasaran (marketing sales) di semester pertama tahun ini mencapai Rp 2,37 triliun atau mengalami kenaikan sebesar 54,6 persen dari periode yang sama tahun lalu yang sebesar Rp 1,53 triliun.
        """
    )
    print(f"Predict Result: {res}")
    print(f"All Steps Executed Completed in {time.time()-start}")
