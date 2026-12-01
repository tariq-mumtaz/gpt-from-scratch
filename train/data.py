import numpy as np

# 1. Read whole file
with open("data/input.txt",mode="r",encoding="utf-8") as f:
    text = f.read()

# 2. The vocubulary: every distinct character, sorted
chars = sorted(set(text))
vocab_size = len(chars)

# 3. Tokenizer : character <--> ID
char_to_id = {}
for i,ch in enumerate(chars):
    char_to_id[ch] = i

id_to_char = {i:ch for i,ch in enumerate(chars)}

def encode(s):
    return [char_to_id[ch] for ch in s]

def decode(ids):
    text = ""
    for i in ids:
        text += id_to_char[i]
    return text

# 4. The whole text as IDs, split 90% / 10%
data = np.array(encode(text))
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


if __name__ == "__main__":
    print(f"Characters : {len(text)}")
    print(f"Text : {text[:300]}")

    print(f"vocabulary : {vocab_size} characters")
    print(repr("".join(chars)))

    print(encode("Hello there"))
    print(decode(encode("Hello there")))

    print(f"train : {len(train_data)}, validation : {len(val_data)}")