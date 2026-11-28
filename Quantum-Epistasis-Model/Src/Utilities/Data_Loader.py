from __future__ import annotations

import numpy as np
import pandas as pd




def load_mtagbfp_13qubit_data(file_path: str, num_qubits: int = 13):
    """
    Loads the complete 13-mutation position mTagBFP dataset.
    Maps it to a 2^13 (8192) coordinate landscape to match TEAS pipeline standards.
    """
    df = pd.read_csv(file_path).copy()
    
    # 1. Standardise the string genotype parsing
    df["binary_genotype"] = df["binary_genotype"].astype(str).str.replace("'", "", regex=False)
    
    # Ensure every string matches the expected 13-character length
    genotype_lengths = df["binary_genotype"].str.len().unique()
    if len(genotype_lengths) > 1 or genotype_lengths[0] != num_qubits:
        raise ValueError(f"Expected genotype strings of length {num_qubits}, but found lengths: {genotype_lengths}")

    # Parse into array: index 0 is the leftmost character in text
    X_observed = np.array(df["binary_genotype"].apply(lambda x: [int(bit) for bit in x]).tolist(), dtype=np.int8)
    
    # 2. Derive computational basis indices using Qiskit little-endian logic
    # Rightmost character is qubit 0; leftmost character is qubit 12.
    state_indices = []
    for genotype in X_observed:
        state_index = 0
        for i, bit in enumerate(genotype):
            if bit == 1:
                qubit = num_qubits - 1 - i  # Little-endian inversion
                state_index |= (1 << qubit)
        state_indices.append(state_index)
        
    state_indices = np.asarray(state_indices, dtype=np.int32)
    
    # Verify sequence coordinate uniqueness
    if len(np.unique(state_indices)) != len(state_indices):
        raise ValueError("Duplicate state indices generated during 13-qubit array conversion.")
        
    fitness_observed = df["brightness_combined"].values.astype(float)
    
    # 3. Construct the comprehensive 2^13 space (8192 variants)
    num_states = 2**num_qubits
    all_indices = np.arange(num_states, dtype=np.int32)
    
    # X_full shape: (8192, 13)
    X_full = ((all_indices[:, None] >> np.arange(num_qubits)) & 1).astype(np.int8)
    
    # Inject sparse observations into the master matrix
    y_full = np.full(num_states, np.nan, dtype=float)
    y_full[state_indices] = fitness_observed
    
    known_idx = np.sort(state_indices)
    missing_idx = np.setdiff1d(all_indices, known_idx, assume_unique=True)
    mutation_orders = X_full.sum(axis=1).astype(np.int8)

    # Derive mutation names from the reference and single-mutant sequences.
    if "aminoacid_sequence" not in df.columns:
        raise ValueError("Missing required column: aminoacid_sequence")

    sequences_by_state = dict(
        zip(state_indices, df["aminoacid_sequence"].astype(str))
    )
    if 0 not in sequences_by_state:
        raise ValueError("An all-zero genotype is required as the reference sequence.")

    reference = sequences_by_state[0]
    mutation_to_qubit = {}
    for qubit in range(num_qubits):
        sequence = sequences_by_state.get(1 << qubit)
        if sequence is None:
            raise ValueError(
                f"Missing single-mutant sequence for qubit {qubit}; "
                "cannot derive mutation_to_qubit."
            )
        if len(sequence) != len(reference):
            raise ValueError("Amino-acid sequences must all have the same length.")

        changes = [
            position
            for position, (old, new) in enumerate(zip(reference, sequence), start=1)
            if old != new
        ]
        if len(changes) != 1:
            raise ValueError(
                f"Expected one amino-acid change for qubit {qubit}, found {changes}."
            )

        position = changes[0]
        mutation = f"{reference[position - 1]}{14-position}{sequence[position - 1]}"
        mutation_to_qubit[mutation] = qubit

    
    
    # Structural metadata recording
    df["state_index"] = state_indices
    df["bitstring"] = [format(index, f"0{num_qubits}b") for index in state_indices]
    df["mutation_order"] = mutation_orders[state_indices]
    df = df.sort_values("state_index", ignore_index=True)
    
    return {
        "data": df,
        "X_full": X_full,
        "y_full": y_full,
        "known_idx": known_idx,
        "missing_idx": missing_idx,
        "mutation_orders": mutation_orders,
        "mutation_to_qubit": mutation_to_qubit,
    }


def parse_mutations(mutation_string: str) -> list[str]:
    """Convert a TEAS mutation label into its component mutations."""
    mutation_string = str(mutation_string).strip()

    if mutation_string == "WT":
        return []

    return mutation_string.split("_")


def extract_position(mutation: str) -> int:
    """Extract the residue position, for example A274T -> 274."""
    return int("".join(filter(str.isdigit, mutation)))


def load_teas_data(
    csv_path: str,
    channel: str,
    num_qubits: int,
):
    data = pd.read_csv(csv_path).copy()

    required_columns = {"mut", channel}
    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    # Sort mutations by biological residue position.
    mutations = sorted(
        {
            mutation
            for mutation_string in data["mut"]
            for mutation in parse_mutations(mutation_string)
        },
        key=extract_position,
    )

    if len(mutations) != num_qubits:
        raise ValueError(
            f"Expected {num_qubits} mutation sites, but found {len(mutations)}: "
            f"{mutations}"
        )

    # Mutation q corresponds directly to qubit q.
    mutation_to_qubit = {
        mutation: qubit
        for qubit, mutation in enumerate(mutations)
    }

    # Convert every measured genotype into its computational-basis index.
    state_indices = []

    for mutation_string in data["mut"]:
        state_index = 0

        for mutation in parse_mutations(mutation_string):
            qubit = mutation_to_qubit[mutation]
            state_index |= 1 << qubit

        state_indices.append(state_index)

    state_indices = np.asarray(state_indices, dtype=np.int32)

    # Each computational-basis state should occur only once.
    if len(np.unique(state_indices)) != len(state_indices):
        duplicated = data.loc[
            pd.Series(state_indices).duplicated(keep=False),
            ["mut", channel],
        ]
        raise ValueError(
            "Duplicate genotypes were found:\n"
            f"{duplicated.to_string(index=False)}"
        )

    fitness_observed = pd.to_numeric(
        data[channel],
        errors="raise",
    ).to_numpy(dtype=float)

    if not np.all(np.isfinite(fitness_observed)):
        raise ValueError("The observed fitness column contains NaN or infinity.")

    num_states = 2**num_qubits
    all_indices = np.arange(num_states, dtype=np.int32)

    # IMPORTANT:
    # X_full[index, q] is the mutation bit associated with qubit q.
    #
    # Therefore X_full is ordered:
    # [x_0, x_1, ..., x_8]
    X_full = (
        (all_indices[:, None] >> np.arange(num_qubits)) & 1
    ).astype(np.int8)

    # Missing experimental fitness values remain NaN.
    y_full = np.full(num_states, np.nan, dtype=float)
    y_full[state_indices] = fitness_observed

    known_idx = np.sort(state_indices)

    missing_idx = np.setdiff1d(
        all_indices,
        known_idx,
        assume_unique=True,
    )

    # Hamming weight is the genotype's mutation order.
    mutation_orders = X_full.sum(axis=1).astype(np.int8)

    data["state_index"] = state_indices
    data["bitstring"] = [
        format(index, f"0{num_qubits}b")
        for index in state_indices
    ]
    data["mutation_order"] = mutation_orders[state_indices]

    data = data.sort_values(
        "state_index",
        ignore_index=True,
    )

    return {
        "data": data,
        "X_full": X_full,
        "y_full": y_full,
        "known_idx": known_idx,
        "missing_idx": missing_idx,
        "mutation_orders": mutation_orders,
        "mutation_to_qubit": mutation_to_qubit,
    }


def split_known_indices_stratified(
    known_idx: np.ndarray,
    mutation_orders: np.ndarray,
    train_fraction: float = 0.70,
    val_fraction_of_hidden: float = 2.0 / 3.0,
    seed: int = 42,
):
    """Make the 70/20/10 split, stratified by mutation order."""

    rng = np.random.default_rng(seed)

    known_idx = np.sort(np.asarray(known_idx, dtype=np.int32))
    known_orders = mutation_orders[known_idx]

    train_parts = []
    validation_parts = []
    test_parts = []

    for order in np.unique(known_orders):
        stratum = known_idx[known_orders == order]
        stratum = rng.permutation(stratum)

        n_train = int(np.round(train_fraction * len(stratum)))
        n_train = min(max(n_train, 1), len(stratum))

        train_part = stratum[:n_train]
        hidden_part = stratum[n_train:]

        if len(hidden_part) == 0:
            validation_part = np.empty(0, dtype=np.int32)
            test_part = np.empty(0, dtype=np.int32)
        elif val_fraction_of_hidden <= 0.0:
            validation_part = np.empty(0, dtype=np.int32)
            test_part = hidden_part
        else:
            n_validation = int(
                np.round(val_fraction_of_hidden * len(hidden_part))
            )
            n_validation = min(max(n_validation, 1), len(hidden_part))

            validation_part = hidden_part[:n_validation]
            test_part = hidden_part[n_validation:]

        train_parts.append(train_part)
        validation_parts.append(validation_part)
        test_parts.append(test_part)

    return (
        np.sort(np.concatenate(train_parts)),
        np.sort(np.concatenate(validation_parts)),
        np.sort(np.concatenate(test_parts)),
    )


def sample_fixed_budget_stratified(
    known_idx: np.ndarray,
    mutation_orders: np.ndarray,
    total_budget: int,
    train_fraction: float = 0.70,
    val_fraction_of_hidden: float = 2.0 / 3.0,
    seed: int = 42
):
    """
    Samples a fixed total number of unique genotypes (total_budget) distributed 
    proportionally across mutation orders, then splits them into train/val/test pools.
    """
    rng = np.random.default_rng(seed)
    
    known_idx = np.sort(np.asarray(known_idx, dtype=np.int32))
    known_orders = mutation_orders[known_idx]
    
    unique_orders, order_counts = np.unique(known_orders, return_counts=True)
    total_known = len(known_idx)
    
    # 1. Distribute total budget proportionally across mutation orders
    proportional_allocations = np.zeros(len(unique_orders), dtype=int)
    remainder_weights = []
    
    for idx, (order, count) in enumerate(zip(unique_orders, order_counts)):
        # Calculate ideal fractional share of the target budget
        exact_share = (count / total_known) * total_budget
        allocated = int(np.floor(exact_share))
        
        # Ensure we don't allocate more than physically exists in this stratum
        proportional_allocations[idx] = min(allocated, count)
        
        # Store remainder tracking to distribute rounding errors fairly
        remainder_weights.append((exact_share - allocated, idx, count))
        
    # Handle rounding discrepancies to hit exactly `total_budget`
    current_total = np.sum(proportional_allocations)
    if current_total < total_budget:
        # Sort by largest decimal remainder descending
        remainder_weights.sort(key=lambda x: x[0], reverse=True)
        for _, idx, count in remainder_weights:
            if current_total >= total_budget:
                break
            # Add one sample if the stratum isn't exhausted
            if proportional_allocations[idx] < count:
                proportional_allocations[idx] += 1
                current_total += 1

    # 2. Extract and split the allocated variants per stratum
    train_parts, validation_parts, test_parts = [], [], []
    

    for order, budget_for_order, max_available in zip(unique_orders, proportional_allocations, order_counts):
        if budget_for_order == 0:
            continue
        
        
        # Isolate and shuffle indices belonging to this specific mutation order
        stratum = known_idx[known_orders == order]
        sampled_stratum = rng.permutation(stratum)[:budget_for_order]
        
        # Calculate internal 70/20/10 split metrics relative to this order's subset budget
        n_train = int(np.round(train_fraction * budget_for_order))
        n_train = min(max(n_train, 1), budget_for_order)  # Guarantee at least 1 sample if budget > 0
        
        train_part = sampled_stratum[:n_train]
        hidden_part = sampled_stratum[n_train:]
        
        if len(hidden_part) == 0:
            validation_part = np.empty(0, dtype=np.int32)
            test_part = np.empty(0, dtype=np.int32)
        elif val_fraction_of_hidden <= 0.0:
            validation_part = np.empty(0, dtype=np.int32)
            test_part = hidden_part
        else:
            n_validation = int(np.round(val_fraction_of_hidden * len(hidden_part)))
            n_validation = min(max(n_validation, 1), len(hidden_part))
            
            validation_part = hidden_part[:n_validation]
            test_part = hidden_part[n_validation:]
            
        train_parts.append(train_part)
        validation_parts.append(validation_part)
        test_parts.append(test_part)
        
    # Combine back into master structured split index arrays
    train_idx = np.sort(np.concatenate(train_parts))
    val_idx = np.sort(np.concatenate(validation_parts))
    test_idx = np.sort(np.concatenate(test_parts))
    
    print(f"\nFinal Combined Split Summary -> Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    print(f"Total Samples: {len(train_idx) + len(val_idx) + len(test_idx)}")
    
    return train_idx, val_idx, test_idx
