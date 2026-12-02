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