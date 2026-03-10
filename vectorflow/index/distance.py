"""
================================================================================
FILE: distance.py
PURPOSE: Distance and Similarity Metrics for Vector Comparison
================================================================================

This module provides optimized distance and similarity metrics used to compare
high-dimensional vectors. These metrics are fundamental to vector search and
are used by indexes to find similar vectors.

KEY CONCEPTS:
-------------
1. Distance Metrics: Measure how "far apart" two vectors are (lower = more similar)
2. Similarity Metrics: Measure how "similar" two vectors are (higher = more similar)

3. Numba JIT Optimization: Functions are compiled to machine code for 10-50x speedup
   - @jit decorator compiles Python to native code
   - nopython=True: Forces compilation without Python fallback (fastest)
   - fastmath=True: Enables aggressive floating-point optimizations
   - parallel=True: Enables parallel execution across CPU cores
   - cache=True: Caches compiled functions for faster startup

SUPPORTED METRICS:
------------------
1. COSINE SIMILARITY (most common for text embeddings)
   - Formula: dot(a,b) / (||a|| * ||b||)
   - Range: [-1, 1] where 1 = identical direction, 0 = orthogonal, -1 = opposite
   - Use for: Text embeddings, document similarity, semantic search
   - Advantages: Magnitude-invariant (only direction matters)

2. EUCLIDEAN DISTANCE (L2 norm)
   - Formula: sqrt(sum((a - b)^2))
   - Range: [0, ∞) where 0 = identical vectors
   - Use for: Image embeddings, spatial data, when magnitude matters
   - Advantages: Intuitive geometric distance

3. DOT PRODUCT
   - Formula: sum(a * b)
   - Range: (-∞, ∞)
   - Use for: Pre-normalized vectors (acts like cosine for unit vectors)
   - Advantages: Fastest computation (no sqrt or division)

PERFORMANCE:
------------
- Single vector comparison: ~1-10 microseconds
- Batch comparison (1 query vs 1000 vectors): ~100-500 microseconds
- Speedup with Numba: 10-50x vs pure Python
- Parallel execution: Near-linear scaling with CPU cores

USAGE EXAMPLE:
--------------
    # Single vector comparison
    similarity = cosine_similarity(vec1, vec2)

    # Batch comparison (efficient for search)
    query = np.array([1.0, 2.0, 3.0])
    database = np.array([[1,2,3], [4,5,6], [7,8,9]])
    similarities = batch_cosine_similarity(query, database)

    # Get appropriate function
    distance_fn = get_distance_function("cosine", batch=True)
    results = distance_fn(query, database)

================================================================================
"""

import numpy as np
from enum import Enum
from typing import Union

# ============================================================================
# NUMBA JIT COMPILATION SETUP
# ============================================================================
# Numba compiles Python functions to machine code for dramatic speedups
# If Numba is not installed, we fall back to pure Python (slower but functional)

try:
    from numba import jit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    # Fallback decorator that does nothing (functions run as normal Python)
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    # prange (parallel range) falls back to normal range
    prange = range


# ============================================================================
# DISTANCE METRIC ENUMERATION
# ============================================================================

class DistanceMetric(str, Enum):
    """
    Enumeration of supported distance/similarity metrics.

    Using str as base class allows direct string comparison and serialization.
    """
    COSINE = "cosine"              # Cosine similarity (most common)
    EUCLIDEAN = "euclidean"        # L2 distance
    L2 = "l2"                      # Alias for euclidean
    DOT = "dot"                    # Dot product
    DOT_PRODUCT = "dot_product"    # Alias for dot


# ============================================================================
# SINGLE VECTOR DISTANCE FUNCTIONS
# ============================================================================
# These functions compare two individual vectors
# Used when you need to compare just a pair of vectors

@jit(nopython=True, fastmath=True, cache=True)
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.

    ALGORITHM EXPLANATION:
    ----------------------
    Cosine similarity measures the cosine of the angle between two vectors.
    It's calculated as: cos(θ) = (a · b) / (||a|| × ||b||)

    Where:
    - a · b is the dot product (sum of element-wise multiplication)
    - ||a|| is the L2 norm (magnitude/length) of vector a
    - ||b|| is the L2 norm of vector b

    INTUITION:
    ----------
    - Returns 1.0 if vectors point in exactly the same direction
    - Returns 0.0 if vectors are perpendicular (orthogonal)
    - Returns -1.0 if vectors point in opposite directions
    - Ignores magnitude, only cares about direction

    EXAMPLE:
    --------
    >>> a = np.array([1, 2, 3])
    >>> b = np.array([2, 4, 6])  # Same direction, different magnitude
    >>> cosine_similarity(a, b)
    1.0  # Identical direction

    >>> a = np.array([1, 0, 0])
    >>> b = np.array([0, 1, 0])  # Perpendicular
    >>> cosine_similarity(a, b)
    0.0  # Orthogonal

    COMPLEXITY:
    -----------
    Time: O(d) where d is the vector dimension
    Space: O(1) constant space

    Args:
        a: First vector (1D numpy array)
        b: Second vector (1D numpy array)

    Returns:
        float: Cosine similarity in range [-1, 1]
    """
    # Step 1: Initialize accumulators
    dot_product = 0.0  # Will hold a · b
    norm_a = 0.0       # Will hold ||a||^2 (squared norm for efficiency)
    norm_b = 0.0       # Will hold ||b||^2

    # Step 2: Single pass through vectors to compute all three values
    # This is more efficient than three separate loops
    for i in range(len(a)):
        # Accumulate dot product: a · b = Σ(a[i] * b[i])
        dot_product += a[i] * b[i]

        # Accumulate squared norms
        # ||a||^2 = Σ(a[i]^2) - we'll take sqrt later
        norm_a += a[i] * a[i]
        norm_b += b[i] * b[i]

    # Step 3: Compute actual norms (square root of squared norms)
    norm_a = np.sqrt(norm_a)
    norm_b = np.sqrt(norm_b)

    # Step 4: Handle edge case - zero vectors
    # If either vector is all zeros, similarity is undefined (return 0)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    # Step 5: Return cosine similarity: (a · b) / (||a|| × ||b||)
    return dot_product / (norm_a * norm_b)


@jit(nopython=True, fastmath=True, cache=True)
def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute L2 (Euclidean) distance between two vectors.

    ALGORITHM EXPLANATION:
    ----------------------
    Euclidean distance is the straight-line distance between two points
    in n-dimensional space. It's the generalization of the Pythagorean theorem.

    Formula: d = sqrt(Σ(a[i] - b[i])^2)

    INTUITION:
    ----------
    - Imagine plotting two points in 2D/3D space
    - Euclidean distance is the length of the straight line connecting them
    - Returns 0 if vectors are identical
    - Larger values mean vectors are further apart
    - Unlike cosine, magnitude matters here

    EXAMPLE:
    --------
    >>> a = np.array([0, 0])
    >>> b = np.array([3, 4])
    >>> euclidean_distance(a, b)
    5.0  # Forms a 3-4-5 right triangle

    COMPLEXITY:
    -----------
    Time: O(d) where d is the vector dimension
    Space: O(1) constant space

    Args:
        a: First vector (1D numpy array)
        b: Second vector (1D numpy array)

    Returns:
        float: Euclidean distance (always >= 0)
    """
    # Step 1: Initialize accumulator for sum of squared differences
    distance = 0.0

    # Step 2: Sum up squared differences for each dimension
    for i in range(len(a)):
        # Calculate difference in this dimension
        diff = a[i] - b[i]

        # Add squared difference to accumulator
        # Squaring ensures distance is always positive
        distance += diff * diff

    # Step 3: Take square root to get actual distance
    # sqrt(Σ(a[i] - b[i])^2) = Euclidean distance
    return np.sqrt(distance)


@jit(nopython=True, fastmath=True, cache=True)
def dot_product(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute dot product (inner product) between two vectors.

    ALGORITHM EXPLANATION:
    ----------------------
    Dot product is the sum of element-wise multiplication.
    Formula: a · b = Σ(a[i] × b[i])

    INTUITION:
    ----------
    - Measures how much two vectors "align" with each other
    - For unit (normalized) vectors, dot product equals cosine similarity
    - Positive: vectors point in similar direction
    - Zero: vectors are perpendicular
    - Negative: vectors point in opposite directions

    WHEN TO USE:
    ------------
    - When vectors are already normalized (unit length)
    - Fastest similarity metric (no sqrt or division needed)
    - In many ML applications (neural networks, etc.)

    EXAMPLE:
    --------
    >>> a = np.array([1, 2, 3])
    >>> b = np.array([4, 5, 6])
    >>> dot_product(a, b)
    32.0  # = 1*4 + 2*5 + 3*6 = 4 + 10 + 18

    COMPLEXITY:
    -----------
    Time: O(d) where d is the vector dimension
    Space: O(1) constant space

    Args:
        a: First vector (1D numpy array)
        b: Second vector (1D numpy array)

    Returns:
        float: Dot product value (range: -∞ to +∞)
    """
    # Initialize accumulator
    result = 0.0

    # Sum up element-wise products
    for i in range(len(a)):
        result += a[i] * b[i]

    return result


# ============================================================================
# BATCH DISTANCE FUNCTIONS
# ============================================================================
# These functions compare one query vector against multiple database vectors
# Much more efficient than calling single-vector functions in a loop
# Uses parallel processing when Numba is available

@jit(nopython=True, parallel=True, fastmath=True, cache=True)
def batch_cosine_similarity(query: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between a query vector and multiple vectors.

    ALGORITHM FLOW:
    ---------------
    1. Pre-compute query vector's norm (only once)
    2. For each database vector (in parallel):
       a. Compute dot product with query
       b. Compute database vector's norm
       c. Calculate similarity: dot / (query_norm * db_norm)
    3. Return array of all similarities

    OPTIMIZATION TECHNIQUES:
    ------------------------
    1. Pre-computation: Query norm calculated only once (not per vector)
    2. Parallel execution: prange processes multiple vectors simultaneously
    3. Single allocation: Output array allocated once, filled in parallel
    4. Cache-friendly: Sequential memory access pattern

    PERFORMANCE:
    ------------
    - For 1000 vectors of dimension 128: ~500 microseconds
    - Parallel speedup: Near-linear with number of CPU cores
    - 10-50x faster than Python loop

    USAGE EXAMPLE:
    --------------
    >>> query = np.array([1.0, 2.0, 3.0])
    >>> database = np.array([
    ...     [1, 2, 3],  # Similar to query
    ...     [4, 5, 6],  # Somewhat similar
    ...     [-1, -2, -3]  # Opposite direction
    ... ])
    >>> batch_cosine_similarity(query, database)
    array([1.0, 0.97, -1.0])  # High, medium, low similarity

    Args:
        query: Query vector (1D array of shape [d])
        vectors: Database vectors (2D array of shape [n, d])
                 where n = number of vectors, d = dimension

    Returns:
        np.ndarray: Array of similarities (shape [n])
    """
    # Step 1: Allocate output array
    # Will hold similarity scores for each database vector
    n = vectors.shape[0]  # Number of database vectors
    similarities = np.empty(n, dtype=np.float32)

    # Step 2: Pre-compute query norm (optimization!)
    # Do this once rather than n times in the loop
    query_norm = 0.0
    for i in range(len(query)):
        query_norm += query[i] * query[i]
    query_norm = np.sqrt(query_norm)

    # Step 3: Handle edge case - zero query vector
    if query_norm == 0.0:
        return np.zeros(n, dtype=np.float32)

    # Step 4: Compute similarity for each database vector
    # prange enables parallel execution across CPU cores
    for idx in prange(n):
        # Initialize accumulators for this vector
        dot = 0.0       # Dot product with query
        vec_norm = 0.0  # Norm of this database vector

        # Compute dot product and norm in single pass
        for i in range(vectors.shape[1]):  # Iterate over dimensions
            dot += query[i] * vectors[idx, i]
            vec_norm += vectors[idx, i] * vectors[idx, i]

        # Compute actual norm
        vec_norm = np.sqrt(vec_norm)

        # Calculate similarity and store result
        if vec_norm == 0.0:
            similarities[idx] = 0.0  # Zero vector edge case
        else:
            similarities[idx] = dot / (query_norm * vec_norm)

    return similarities


@jit(nopython=True, parallel=True, fastmath=True, cache=True)
def batch_euclidean_distance(query: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """
    Compute L2 distance between a query vector and multiple vectors.

    ALGORITHM FLOW:
    ---------------
    1. For each database vector (in parallel):
       a. Compute sum of squared differences
       b. Take square root to get distance
    2. Return array of all distances

    OPTIMIZATION:
    -------------
    - Parallel execution with prange
    - Single memory allocation
    - Efficient cache usage

    Args:
        query: Query vector (1D array of shape [d])
        vectors: Database vectors (2D array of shape [n, d])

    Returns:
        np.ndarray: Array of distances (shape [n], all values >= 0)
    """
    n = vectors.shape[0]
    distances = np.empty(n, dtype=np.float32)

    # Parallel loop over all database vectors
    for idx in prange(n):
        dist = 0.0

        # Sum squared differences across all dimensions
        for i in range(vectors.shape[1]):
            diff = query[i] - vectors[idx, i]
            dist += diff * diff

        # Store the actual distance (square root)
        distances[idx] = np.sqrt(dist)

    return distances


@jit(nopython=True, parallel=True, fastmath=True, cache=True)
def batch_dot_product(query: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """
    Compute dot product between a query vector and multiple vectors.

    FASTEST METRIC:
    ---------------
    This is the fastest similarity metric because:
    - No square roots (unlike cosine/euclidean)
    - No division (unlike cosine)
    - Just multiplication and addition

    WHEN TO USE:
    ------------
    - When all vectors are pre-normalized to unit length
    - For normalized vectors, dot product = cosine similarity
    - In neural networks and many ML applications

    Args:
        query: Query vector (1D array of shape [d])
        vectors: Database vectors (2D array of shape [n, d])

    Returns:
        np.ndarray: Array of dot products (shape [n])
    """
    n = vectors.shape[0]
    products = np.empty(n, dtype=np.float32)

    # Parallel loop over database vectors
    for idx in prange(n):
        prod = 0.0

        # Sum element-wise products
        for i in range(vectors.shape[1]):
            prod += query[i] * vectors[idx, i]

        products[idx] = prod

    return products


# ============================================================================
# OPTIMIZED VARIANTS
# ============================================================================

@jit(nopython=True, parallel=True, fastmath=True, cache=True)
def batch_cosine_similarity_normalized(
    query: np.ndarray, vectors: np.ndarray
) -> np.ndarray:
    """
    Compute cosine similarity for pre-normalized (unit length) vectors.

    OPTIMIZATION TRICK:
    -------------------
    For unit vectors (||v|| = 1), cosine similarity simplifies:

    cos(θ) = (a · b) / (||a|| × ||b||)
           = (a · b) / (1 × 1)
           = a · b

    So we can just use dot product! Much faster (no sqrt, no division).

    WHEN TO USE:
    ------------
    - When you've pre-normalized your vectors
    - In production systems where normalization happens once during ingestion
    - Can provide 2-3x speedup over regular cosine similarity

    REQUIREMENT:
    ------------
    Both query and all database vectors MUST be normalized to unit length.
    If not normalized, results will be incorrect!

    Args:
        query: Normalized query vector (||query|| = 1)
        vectors: Normalized database vectors (||v|| = 1 for all v)

    Returns:
        np.ndarray: Array of similarity scores (same as cosine similarity)
    """
    # For normalized vectors, cosine = dot product
    return batch_dot_product(query, vectors)


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_distance_function(metric: Union[str, DistanceMetric], batch: bool = False):
    """
    Factory function to get the appropriate distance/similarity function.

    This is useful for:
    - Dynamic metric selection based on user input
    - Switching metrics at runtime
    - Generic code that works with any metric

    USAGE EXAMPLE:
    --------------
    >>> # Get function based on user input
    >>> user_metric = "cosine"  # From config or API request
    >>> distance_fn = get_distance_function(user_metric, batch=True)
    >>>
    >>> # Now use it
    >>> results = distance_fn(query, database)

    Args:
        metric: Distance metric name (str or DistanceMetric enum)
        batch: If True, return batch function; if False, return single-vector function

    Returns:
        Callable: The appropriate distance/similarity function

    Raises:
        ValueError: If metric is not recognized
    """
    # Normalize to lowercase for case-insensitive matching
    if isinstance(metric, str):
        metric = metric.lower()

    if batch:
        # Return batch (vectorized) functions
        if metric in (DistanceMetric.COSINE, "cosine"):
            return batch_cosine_similarity
        elif metric in (DistanceMetric.EUCLIDEAN, DistanceMetric.L2, "euclidean", "l2"):
            return batch_euclidean_distance
        elif metric in (DistanceMetric.DOT, DistanceMetric.DOT_PRODUCT, "dot", "dot_product"):
            return batch_dot_product
        else:
            raise ValueError(f"Unsupported distance metric: {metric}")
    else:
        # Return single-vector functions
        if metric in (DistanceMetric.COSINE, "cosine"):
            return cosine_similarity
        elif metric in (DistanceMetric.EUCLIDEAN, DistanceMetric.L2, "euclidean", "l2"):
            return euclidean_distance
        elif metric in (DistanceMetric.DOT, DistanceMetric.DOT_PRODUCT, "dot", "dot_product"):
            return dot_product
        else:
            raise ValueError(f"Unsupported distance metric: {metric}")


def is_similarity_metric(metric: Union[str, DistanceMetric]) -> bool:
    """
    Determine if a metric is a similarity (higher = better) or distance (lower = better).

    This is important for sorting search results:
    - Similarity metrics: Sort descending (highest scores first)
    - Distance metrics: Sort ascending (lowest distances first)

    CLASSIFICATION:
    ---------------
    Similarity metrics (higher = more similar):
    - Cosine similarity: Range [- 1, 1]
    - Dot product: Range (-∞, ∞)

    Distance metrics (lower = more similar):
    - Euclidean distance: Range [0, ∞)

    Args:
        metric: Distance metric name

    Returns:
        bool: True if similarity metric (higher is better),
              False if distance metric (lower is better)
    """
    if isinstance(metric, str):
        metric = metric.lower()

    # Cosine and dot product are similarity metrics
    return metric in (
        DistanceMetric.COSINE, "cosine",
        DistanceMetric.DOT, DistanceMetric.DOT_PRODUCT, "dot", "dot_product"
    )
