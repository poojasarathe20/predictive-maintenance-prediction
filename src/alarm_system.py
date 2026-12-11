
import numpy as np


def generate_persistent_alarms(
    probabilities,
    engine_ids,
    cycles,
    threshold=0.5,
    persistence_k=3
):
    """Generate alarms after consecutive high-risk predictions."""

    probabilities = np.asarray(probabilities)
    engine_ids = np.asarray(engine_ids)
    cycles = np.asarray(cycles)

    if not (
        len(probabilities) == len(engine_ids) == len(cycles)
    ):
        raise ValueError("Input arrays must have equal lengths.")

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    if persistence_k <= 0:
        raise ValueError("persistence_k must be positive.")

    alarms = np.zeros(len(probabilities), dtype=int)

    # Process each engine independently
    for engine_id in np.unique(engine_ids):

        indices = np.where(engine_ids == engine_id)[0]

        # Sort predictions by cycle
        indices = indices[
            np.argsort(cycles[indices])
        ]

        consecutive_count = 0
        previous_cycle = None

        for index in indices:

            current_cycle = cycles[index]

            # Reset if there is a gap in cycles
            if (
                previous_cycle is not None
                and current_cycle != previous_cycle + 1
            ):
                consecutive_count = 0

            if probabilities[index] >= threshold:
                consecutive_count += 1
            else:
                consecutive_count = 0

            if consecutive_count >= persistence_k:
                alarms[index] = 1

            previous_cycle = current_cycle

    return alarms
