# Contributing to VectorFlow

Thank you for your interest in contributing to VectorFlow! This document provides guidelines and instructions for contributing.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [How to Contribute](#how-to-contribute)
- [Coding Standards](#coding-standards)
- [Testing Guidelines](#testing-guidelines)
- [Documentation](#documentation)
- [Submitting Changes](#submitting-changes)

---

## Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Focus on what is best for the community
- Show empathy towards other community members

---

## Getting Started

### Prerequisites

- Python 3.10 or higher
- Git
- Familiarity with vector databases and similarity search

### Development Setup

```bash
# 1. Fork the repository on GitHub

# 2. Clone your fork
git clone https://github.com/YOUR_USERNAME/vectorflow.git
cd vectorflow

# 3. Add upstream remote
git remote add upstream https://github.com/vectorflow/vectorflow.git

# 4. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 5. Install dependencies (including dev tools)
pip install -r requirements.txt
pip install -r requirements-dev.txt

# 6. Verify setup
python3 validate_implementation.py
pytest tests/unit/ -v
```

---

## How to Contribute

### Reporting Bugs

1. Check if the bug has already been reported
2. Create a new issue with:
   - Clear title and description
   - Steps to reproduce
   - Expected vs actual behavior
   - System information (OS, Python version)
   - Code samples if applicable

### Suggesting Enhancements

1. Check if the enhancement has been suggested
2. Create an issue describing:
   - The problem it solves
   - Proposed solution
   - Alternative solutions considered
   - Examples of usage

### Pull Requests

1. Create a feature branch:
   ```bash
   git checkout -b feature/my-new-feature
   ```

2. Make your changes following our [Coding Standards](#coding-standards)

3. Add tests for new functionality

4. Update documentation

5. Commit your changes:
   ```bash
   git commit -m "Add feature: description"
   ```

6. Push to your fork:
   ```bash
   git push origin feature/my-new-feature
   ```

7. Open a Pull Request on GitHub

---

## Coding Standards

### Python Style

We follow PEP 8 with some modifications:

- **Line Length**: 100 characters (not 79)
- **Imports**: Organized in three groups (standard library, third-party, local)
- **Docstrings**: Google style
- **Type Hints**: Required for all public functions

### Code Formatting

Use Black for formatting:

```bash
black vectorflow/
```

### Linting

Use Ruff for linting:

```bash
ruff vectorflow/
```

### Type Checking

Use mypy for type checking:

```bash
mypy vectorflow/
```

### Example

```python
"""
Module-level docstring explaining purpose.
"""

from typing import List, Optional
import numpy as np

from vectorflow.storage import VectorStore


class MyClass:
    """
    Class docstring.

    Attributes:
        attribute1: Description of attribute1
        attribute2: Description of attribute2
    """

    def __init__(self, param1: int, param2: str = "default"):
        """
        Initialize the class.

        Args:
            param1: Description of param1
            param2: Description of param2 (default: "default")
        """
        self.attribute1 = param1
        self.attribute2 = param2

    def my_method(self, input_data: List[float]) -> Optional[np.ndarray]:
        """
        Method docstring.

        ALGORITHM:
        ----------
        Step-by-step explanation of what this does.

        COMPLEXITY:
        -----------
        Time: O(n)
        Space: O(1)

        Args:
            input_data: Description of input

        Returns:
            Description of return value

        Raises:
            ValueError: When input is invalid
        """
        # Implementation with educational comments
        if not input_data:
            raise ValueError("Input data cannot be empty")

        # Step 1: Process data
        result = np.array(input_data, dtype=np.float32)

        return result
```

---

## Testing Guidelines

### Writing Tests

1. **Test File Naming**: `test_<module_name>.py`
2. **Test Class Naming**: `Test<ClassName>`
3. **Test Function Naming**: `test_<what_it_tests>`

### Test Structure

```python
import pytest
from vectorflow import VectorStore


class TestVectorStore:
    """Tests for VectorStore class."""

    @pytest.fixture
    def vector_store(self):
        """Create a vector store for testing."""
        return VectorStore(dimension=128)

    def test_add_vectors(self, vector_store):
        """Test adding vectors to store."""
        vectors = np.random.rand(10, 128).astype(np.float32)
        ids = vector_store.add_vectors(vectors)

        assert len(ids) == 10
        assert all(isinstance(i, int) for i in ids)

    def test_add_vectors_invalid_dimension(self, vector_store):
        """Test that invalid dimensions raise error."""
        vectors = np.random.rand(10, 64).astype(np.float32)

        with pytest.raises(ValueError, match="dimension mismatch"):
            vector_store.add_vectors(vectors)
```

### Running Tests

```bash
# Run all tests
pytest tests/unit/ -v

# Run specific test file
pytest tests/unit/test_vector_store.py -v

# Run with coverage
pytest tests/unit/ --cov=vectorflow --cov-report=html

# Run specific test
pytest tests/unit/test_vector_store.py::TestVectorStore::test_add_vectors -v
```

### Test Coverage

- Aim for **>80% code coverage**
- All new features must have tests
- Bug fixes should include regression tests

---

## Documentation

### Code Documentation

1. **Module Docstrings**: Explain file purpose, key concepts
2. **Class Docstrings**: Describe class responsibility, attributes
3. **Function Docstrings**: Include args, returns, raises, examples
4. **Inline Comments**: Explain complex logic step-by-step

### Educational Comments

VectorFlow prioritizes educational value:

```python
def search(self, query: np.ndarray, top_k: int) -> List[Tuple[int, float]]:
    """
    Search for similar vectors.

    ALGORITHM:
    ----------
    Uses HNSW graph traversal for O(log n) search.

    1. Start at entry point (highest layer)
    2. Greedily descend to bottom layer
    3. Perform beam search at bottom
    4. Return top-K nearest neighbors

    COMPLEXITY:
    -----------
    Time: O(log n * ef)
    Space: O(ef)

    Args:
        query: Query vector
        top_k: Number of results to return

    Returns:
        List of (vector_id, score) tuples, sorted by score

    Example:
        >>> index = HNSWIndex(store)
        >>> results = index.search(query, top_k=10)
        >>> print(f"Found {len(results)} results")
    """
    # Implementation...
```

### User Documentation

Update relevant docs when making changes:

- `README.md` - For major features
- `docs/guides/` - For user-facing changes
- `docs/api/` - For API changes
- `docs/advanced/` - For advanced features

---

## Submitting Changes

### Before Submitting

1. **Run tests**: All tests must pass
   ```bash
   pytest tests/unit/ -v
   ```

2. **Format code**: Use Black
   ```bash
   black vectorflow/
   ```

3. **Lint code**: Fix all Ruff warnings
   ```bash
   ruff vectorflow/
   ```

4. **Update docs**: Add/update documentation

5. **Add CHANGELOG entry**: Document your changes

### Pull Request Process

1. **Title**: Clear, concise description
   - ✅ "Add HNSW delete operation support"
   - ❌ "Fix stuff"

2. **Description**: Include:
   - What changes were made
   - Why they were made
   - How to test them
   - Related issues

3. **Review**: Address reviewer feedback

4. **Merge**: Maintainers will merge when ready

### Commit Message Guidelines

Format: `<type>: <description>`

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `test`: Test additions/changes
- `refactor`: Code refactoring
- `perf`: Performance improvements
- `chore`: Maintenance tasks

Examples:
- `feat: add HNSW delete operation`
- `fix: correct cosine similarity calculation`
- `docs: update API reference for search endpoint`
- `test: add tests for metadata filtering`

---

## Development Workflow

### Feature Development

```bash
# 1. Update main branch
git checkout main
git pull upstream main

# 2. Create feature branch
git checkout -b feature/my-feature

# 3. Make changes and commit
git add .
git commit -m "feat: add my feature"

# 4. Push to fork
git push origin feature/my-feature

# 5. Open Pull Request on GitHub
```

### Keeping Fork Updated

```bash
# Fetch upstream changes
git fetch upstream

# Merge into main
git checkout main
git merge upstream/main

# Push to fork
git push origin main
```

---

## Questions?

- Open an issue for questions
- Join our discussions on GitHub
- Check existing documentation

---

Thank you for contributing to VectorFlow! 🚀
