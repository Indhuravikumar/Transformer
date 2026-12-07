
import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(10)

sentence = "the boy is running in the park the girl is reading a book the boy is playing"

tokens = sentence.split()
vocabulary = sorted(set(tokens))

word_index = {word: i for i, word in enumerate(vocabulary)}
index_word = {i: word for word, i in word_index.items()}

input_data = torch.tensor([word_index[word] for word in tokens])


class NextWordTransformer(nn.Module):
    def __init__(self, size, dimension=32):
        super(NextWordTransformer, self).__init__()

        self.embedding = nn.Embedding(size, dimension)
        self.position = nn.Parameter(torch.randn(1, 50, dimension))

        self.attention_layer = nn.MultiheadAttention(
            dimension, 2, batch_first=True
        )

        self.output_layer = nn.Linear(dimension, size)

    def forward(self, inputs):
        length = inputs.shape[1]

        embedded = self.embedding(inputs)
        embedded = embedded + self.position[:, :length, :]

        mask = torch.triu(
            torch.ones(length, length, device=inputs.device),
            diagonal=1
        ).bool()

        result, _ = self.attention_layer(
            embedded, embedded, embedded, attn_mask=mask
        )

        return self.output_layer(result)


network = NextWordTransformer(len(vocabulary))

optimizer = optim.Adam(network.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()

X = input_data[:-1].unsqueeze(0)
Y = input_data[1:].unsqueeze(0)

for step in range(300):
    network.train()

    predictions = network(X)

    error = criterion(
        predictions.reshape(-1, len(vocabulary)),
        Y.reshape(-1)
    )

    optimizer.zero_grad()
    error.backward()
    optimizer.step()

    if (step + 1) % 50 == 0:
        print("Step:", step + 1, "Loss:", round(error.item(), 4))


def next_word_predictor(user_text):
    network.eval()

    input_words = user_text.lower().split()

    if len(input_words) == 0 or any(
        word not in word_index for word in input_words
    ):
        return "Enter words from vocabulary: " + ", ".join(vocabulary)

    encoded = torch.tensor(
        [word_index[word] for word in input_words]
    ).unsqueeze(0)

    with torch.no_grad():
        result = network(encoded)

    predicted_index = result[0, -1].argmax().item()

    return index_word[predicted_index]


print("\nTransformer Next Word Prediction")

user_input = input("Enter a sentence: ")

answer = next_word_predictor(user_input)

print("Input sentence:", user_input)
print("Next predicted word:", answer)
