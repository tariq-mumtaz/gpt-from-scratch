import numpy as np
from data import vocab_size, id_to_char,char_to_id,encode,decode,data,train_data,val_data


counts = np.zeros((vocab_size,vocab_size),dtype=np.int64)
print(counts.shape)


for a,b in zip(train_data[:-1], train_data[1:]):
    counts[a,b] += 1

print(f"Pairs counted : {counts.sum()}")

# whats follow "q"
q = char_to_id["q"]
for b in np.argsort(counts[q])[::-1][:3]:
    print(f"q --> {repr(decode([b]))}, {counts[q,b]}")

# Counts --> probabilities, row by row
# add 1 to every count so no pair have probability exactly 0)
smoothed = counts +1
probs = smoothed/smoothed.sum(axis=1,keepdims=True)
print(f"row 'q' sums to : {probs[q].sum()}")

# Generate: start after a new line, pick each new character from its row

rng = np.random.default_rng(42)
current = char_to_id["\n"]
out =[]
for _ in range(300):
    
    current = int(rng.choice(vocab_size,p=probs[current]))
    out.append(current)
print(decode(out))


# print(f"shape : {probs.shape}")
# print(f"Q Row : {probs[q].sum()}")


# # print q id
# print(q)
# # print q row
# print(counts[q])
# # apply argsort
# sorted_counts = np.argsort(counts[q])
# print(sorted_counts)
# reverse_count = sorted_counts[::-1]
# print(reverse_count)
# # top 3
# top_counts = reverse_count[:3]
# print(top_counts)