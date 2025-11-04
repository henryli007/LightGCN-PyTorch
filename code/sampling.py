"""Pure-Python replacement for the C++ sampling extension.

Implements the same API as the C++ module:
- sample_negative(user_num, item_num, train_num, allPos, neg_num) -> np.array shape (user_num*perUserNum, neg_num+2)
- sample_negative_ByUser(users, item_num, allPos, neg_num) -> np.array shape (len(users), neg_num+2)
- seed(seed)

This is intentionally simple and matches the original C++ behaviour (not optimized).
"""
import random
import numpy as np


def seed(s):
    random.seed(int(s))
    np.random.seed(int(s))


def randint_(end):
    return random.randrange(end)


def sample_negative(user_num, item_num, train_num, allPos, neg_num):
    # perUserNum matches C++: train_num // user_num
    perUserNum = int(train_num // user_num)
    row = neg_num + 2
    total = user_num * perUserNum
    S = np.empty((total, row), dtype=np.int32)

    for user in range(user_num):
        pos_item = list(allPos[user])
        if len(pos_item) == 0:
            # fill with -1 if user has no positive (keep same shape)
            for pair_i in range(perUserNum):
                base = user * perUserNum + pair_i
                S[base, :] = -1
            continue
        for pair_i in range(perUserNum):
            base = user * perUserNum + pair_i
            S[base, 0] = user
            S[base, 1] = pos_item[randint_(len(pos_item))]
            for index in range(2, neg_num + 2):
                while True:
                    negitem = randint_(item_num)
                    if negitem in pos_item:
                        continue
                    S[base, index] = negitem
                    break
    return S


def sample_negative_ByUser(users, item_num, allPos, neg_num):
    row = neg_num + 2
    col = len(users)
    S = np.empty((col, row), dtype=np.int32)
    for i, user in enumerate(users):
        pos_item = list(allPos[user])
        if len(pos_item) == 0:
            S[i, :] = -1
            continue
        S[i, 0] = user
        S[i, 1] = pos_item[randint_(len(pos_item))]
        for neg_i in range(2, row):
            while True:
                negitem = randint_(item_num)
                if negitem in pos_item:
                    continue
                S[i, neg_i] = negitem
                break
    return S
