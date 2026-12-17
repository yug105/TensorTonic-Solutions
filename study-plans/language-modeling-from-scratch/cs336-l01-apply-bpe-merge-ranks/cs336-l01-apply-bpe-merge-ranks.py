
def encode(text: str, merges: list[list[int]]) -> list[int]:
    arr = list(text.encode("utf-8"))

    for left, right, new in merges:
        vec = []
        i = 0

        while i < len(arr):
            if (i < len(arr) - 1 and
                arr[i] == left and arr[i + 1] == right):

                vec.append(new)
                i += 2

            else:
                vec.append(arr[i])
                i += 1

        arr = vec

    return arr


def decode(ids: list[int], vocab: dict[int, list[int]]) -> str:
    byte_list = []

    for token_id in ids:
        byte_list.extend(vocab[token_id])

    return bytes(byte_list).decode("utf-8")
