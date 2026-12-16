
from collections import Counter

def train_bpe(corpus: list[str], vocab_size: int) -> dict:

    # Step 1: Initialize the 256 byte tokens
    token = {}

    for i in range(256):
        token[i] = bytes([i])

    # Step 2: Convert each string into UTF-8 byte values
    sequence = []

    for c in corpus:
        encoded = c.encode("utf-8")
        sequence.append(list(encoded))

    vocab = []
    merges = []

    next_id = 256

    # Step 3: Keep merging until vocabulary reaches target size
    while next_id < vocab_size:

        # Step 4: Count adjacent pairs across all sequences
        pq_count = Counter()

        for seq in sequence:
            for i in range(len(seq) - 1):
                pq = (seq[i], seq[i + 1])
                pq_count[pq] += 1

        # Stop if no pairs remain
        if not pq_count:
            break

        # Step 5: Find the most frequent pair.
        # Ties: compare complete left bytes, then right bytes.
        def get_frequency(pair):
            return (
                pq_count[pair],
                token[pair[0]],
                token[pair[1]]
            )

        best_pair = max(pq_count, key=get_frequency)

        # Step 6: Create a new token
        left = best_pair[0]
        right = best_pair[1]

        new_bytes = token[left] + token[right]
        token[next_id] = new_bytes

        # Save vocabulary and merge information
        vocab.append([next_id, list(new_bytes)])
        merges.append([left, right, next_id])

        # Step 7: Replace matching pairs, left to right
        for index in range(len(sequence)):

            seq = sequence[index]
            newseq = []
            i = 0

            while i < len(seq):

                if (
                    i + 1 < len(seq)
                    and seq[i] == left
                    and seq[i + 1] == right
                ):
                    newseq.append(next_id)
                    i += 2

                else:
                    newseq.append(seq[i])
                    i += 1

            sequence[index] = newseq

        # Step 8: Move to the next token ID
        next_id += 1

    return {
        "vocab": vocab,
        "merges": merges
    }
