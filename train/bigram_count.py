import numpy as np
import pandas as pd
from data import vocab_size, id_to_char,char_to_id,encode,decode,data,train_data,val_data,chars


counts = np.zeros((vocab_size,vocab_size),dtype=np.int64)
print(counts.shape)


for a,b in zip(train_data[:-1], train_data[1:]):
    counts[a,b] += 1

print(f"Pairs counted : {counts.sum()}")

lables = [repr(c) for c in chars]
table = pd.DataFrame(counts,index=lables,columns=lables)
# print(table)
row = table.loc["'q'"]
# print(row[row > 0])

# whats follow "q"
q = char_to_id["q"]
# print(np.argsort(counts[q]))
# print(np.argsort(counts[q])[::-1][:3])

for b in np.argsort(counts[q])[::-1][:3]:
    print(f"q --> {repr(decode([b]))}, {counts[q,b]}")

# Counts --> probabilities, row by row
# add 1 to every count so no pair have probability exactly 0)
smoothed = counts + 1
probs = smoothed/smoothed.sum(axis=1,keepdims=True)
print(f"row 'q' sums to : {probs[q].sum()}")

# Generate: start after a new line, pick each new character from its row

rng = np.random.default_rng(42)
current = char_to_id["\n"]

out =[]
for _ in range(300):
    current = int(rng.choice(vocab_size,p=probs[current]))
    out.append(current)
# print(decode(out))

def loss(data):
    current = data[:-1]
    following = data[1:]
    p = probs[current,following]
    print(p.shape)
    return -np.log(p).mean()

print(vocab_size)
print("loss if guessing randomly:", np.log(vocab_size))
print("train loss:", loss(train_data))
print("validation loss:", loss(val_data))


