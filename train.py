""" Train the chatbot model and save it as model.h5 """

# -------------------- Imports --------------------
import nltk
import json
import pickle
import numpy as np
import random
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.optimizers import SGD
from nltk.stem import WordNetLemmatizer

# -------------------- Download NLTK Resources --------------------
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')

# -------------------- Initialization --------------------
lemmatizer = WordNetLemmatizer()
words = []
classes = []
documents = []
ignore_words = ['?', '!', '', "'"]

# -------------------- Load and Parse Data --------------------
with open('intents.json') as file:
    intents = json.load(file)

# -------------------- Tokenization and Preprocessing --------------------
for intent in intents['intents']:
    for pattern in intent['patterns']:
        tokens = nltk.word_tokenize(pattern)
        words.extend(tokens)
        documents.append((tokens, intent['tag']))

        if intent['tag'] not in classes:
            classes.append(intent['tag'])

# Lemmatize and lowercase words
words = [lemmatizer.lemmatize(w.lower()) for w in words if w not in ignore_words]
words = sorted(set(words))
classes = sorted(set(classes))

# -------------------- Save Words and Classes --------------------
pickle.dump(words, open('word.pkl', 'wb'))
pickle.dump(classes, open('class.pkl', 'wb'))

# -------------------- Prepare Training Data --------------------
training = []
output_empty = [0] * len(classes)

for doc in documents:
    bag = []
    pattern_words = [lemmatizer.lemmatize(word.lower()) for word in doc[0]]

    for w in words:
        bag.append(1 if w in pattern_words else 0)

    output_row = list(output_empty)
    output_row[classes.index(doc[1])] = 1
    training.append([bag, output_row])

random.shuffle(training)
training = np.array(training, dtype=object)

x_train = list(training[:, 0])
y_train = list(training[:, 1])

print("Training data prepared successfully.")

# -------------------- Build Model --------------------
model = Sequential()
model.add(Dense(150, input_shape=(len(x_train[0]),), activation='relu'))
model.add(Dropout(0.1))
model.add(Dense(150, activation='relu'))
model.add(Dropout(0.1))
model.add(Dense(len(y_train[0]), activation='softmax'))

# -------------------- Compile Model --------------------
sgd = SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])

# -------------------- Train Model --------------------
model.fit(np.array(x_train), np.array(y_train), epochs=250, batch_size=5, verbose=1)
model.save('model.h5')  # ✅ Correct usage: just pass the filename

print("Model trained and saved successfully.")

# -------------------- Evaluate Model --------------------
loss, accuracy = model.evaluate(np.array(x_train), np.array(y_train))
print(f'Accuracy: {accuracy:.2f}')
print(f'Loss: {loss:.2f}')
