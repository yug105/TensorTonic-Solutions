def memory_accountant(
    param_shapes: list[list[int]], param_bytes_per_element: int,
    grad_bytes_per_element: int, activation_shapes: list[list[int]],
    activation_bytes_per_element: int, optimizer: str,
    optimizer_bytes_per_element: int,
) -> dict:
    """
    Returns integer byte counts for parameters, gradients, activations, optimizer_state, and total.
    """
    ss = 0
    for s in param_shapes:
        i = 1
        for j in s:
            i *= j
        ss += i

    parameters = ss * param_bytes_per_element
    gradients = grad_bytes_per_element * ss

    sss = 0
    for s in activation_shapes:
        i = 1
        for j in s:
            i *= j
        sss += i

    activations = activation_bytes_per_element * sss

    if optimizer == "sgd":
        copies = 0
    elif optimizer == "adagrad":
        copies = 1
    elif optimizer == "adam":
        copies = 2

    optimizer_state = copies * ss * optimizer_bytes_per_element

    total = parameters + gradients + activations + optimizer_state

    return {
        "parameters": parameters,
        "gradients": gradients,
        "activations": activations,
        "optimizer_state": optimizer_state,
        "total": total
    }
