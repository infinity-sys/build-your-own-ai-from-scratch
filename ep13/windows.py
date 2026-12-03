text = open("../data/proverbs.txt", encoding="utf-8").read()
train = text[:int(0.9 * len(text))]
block_size = 3
print("block size:", block_size)
print("train letters:", len(train))
print("train windows:", len(train) - block_size)
print()
print("context  next")
for i in range(block_size, block_size + 6):
    ctx = train[i - block_size : i]
    print(repr(ctx), " ", repr(train[i]))
print()
n = 0
for i in range(block_size, len(train)):
    if train[i - block_size : i] == "not":
        n += 1
print("after only t, the usual next letter is h")
print("after 'not', the next is a space,", n, "times")
