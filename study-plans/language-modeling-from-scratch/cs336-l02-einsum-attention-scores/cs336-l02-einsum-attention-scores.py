import math
import torch

def attention_scores(q, k, num_heads):
    """
    Returns: tensor of shape (batch, heads, query_length, key_length)
    """

    print("\n--- ORIGINAL INPUTS ---")
    print("Q:")
    print(q)
    print("Q shape:", q.shape)

    print("\nK:")
    print(k)
    print("K shape:", k.shape)

    batch_size, query_length, model_width = q.shape
    key_length = k.shape[1]
    head_width = model_width // num_heads

    print("\n--- DIMENSIONS ---")
    print("Batch size:", batch_size)
    print("Query length:", query_length)
    print("Key length:", key_length)
    print("Model width:", model_width)
    print("Number of heads:", num_heads)
    print("Head width:", head_width)

    # Reshape Q
    q_heads = q.reshape(
        batch_size, query_length, num_heads, head_width
    )

    print("\n--- Q AFTER RESHAPE ---")
    print(q_heads)
    print("Q shape:", q_heads.shape)

    # Transpose Q
    q_heads = q_heads.transpose(1, 2)

    print("\n--- Q AFTER TRANSPOSE ---")
    print(q_heads)
    print("Q shape:", q_heads.shape)

    # Reshape K
    k_heads = k.reshape(
        batch_size, key_length, num_heads, head_width
    )

    print("\n--- K AFTER RESHAPE ---")
    print(k_heads)
    print("K shape:", k_heads.shape)

    # Transpose K
    k_heads = k_heads.transpose(1, 2)

    print("\n--- K AFTER TRANSPOSE ---")
    print(k_heads)
    print("K shape:", k_heads.shape)

    # Calculate attention scores
    scores = torch.einsum(
        "bhqd,bhkd->bhqk",
        q_heads,
        k_heads
    )

    print("\n--- ATTENTION SCORES ---")
    print(scores)
    print("Scores shape:", scores.shape)

    # Scale scores
    scores = scores / math.sqrt(head_width)

    print("\n--- FINAL SCALED SCORES ---")
    print(scores)
    print("Final shape:", scores.shape)

    return scores


# Example input
q = torch.tensor([[
    [1., 2., 3., 4.],
    [5., 6., 7., 8.]
]])

k = torch.tensor([[
    [1., 2., 3., 4.],
    [5., 6., 7., 8.]
]])

result = attention_scores(q, k, num_heads=2)