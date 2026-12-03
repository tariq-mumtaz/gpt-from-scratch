import numpy as np
import pandas as pd

text = "hello hello"

# Vocabulary and Ids
chars = sorted(set(text))
vocab_size = len(chars)

# char to id
char_to_id = {}

for i,ch in enumerate(chars):
    char_to_id[ch] = i

data_list =[]
for ch in text:
    data_list.append(char_to_id[ch])
    
data = np.array(data_list)

print(f"Chars : {chars}")
print(f"Data List : {data_list}")
print(f"data : {data}, type : {type(data)}")
print(f"vocab size : {vocab_size}")

# counts the pairs, printing every step
counts = np.zeros((vocab_size,vocab_size),dtype=np.int64)
print(f"counts : {counts}")
for a,b in zip(data[:-1],data[1:]):
    counts[a,b] += 1
    print(f"{chars[a]!r} -> {chars[b]!r} counts[{a},{b}] is now {counts[a,b]}")

# print using pandas
labels = [repr(c) for c in chars]
table = pd.DataFrame(counts,index=labels,columns=labels)
print(table)

# smooth data, so that lost do not get infinite
# smoothed shape is 5x5
smoothed = counts+1

# now sum, it will be row wise sum and shape will be 5x1 
tsum = smoothed.sum(axis=1, keepdims=True)
# calculate probability divide smoothed each row element with its row wise sum
probs = smoothed/tsum

hsum = probs[char_to_id['h']].sum()
print(hsum)