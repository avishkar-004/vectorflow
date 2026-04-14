# Installation Guide

This guide will help you install and set up VectorFlow on your system.

## System Requirements

### Minimum Requirements
- **Python**: 3.10 or higher
- **RAM**: 4GB (8GB+ recommended for large datasets)
- **Disk Space**: 1GB for installation, more for data storage
- **OS**: Linux, macOS, or Windows

### Recommended Requirements
- **Python**: 3.11+
- **RAM**: 16GB+
- **Disk Space**: SSD with 10GB+ free space
- **CPU**: Multi-core processor (for parallel processing)

---

## Installation Methods

### Method 1: Install from Source (Recommended for Learning)

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/vectorflow.git
cd vectorflow

# 2. Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Validate installation
python3 validate_implementation.py
```

### Method 2: Install with pip (Future)

```bash
# Coming soon
pip install vectorflow
```

---

## Dependencies

VectorFlow requires the following Python packages:

### Core Dependencies
- `numpy>=1.24.0` - Array operations and linear algebra
- `numba>=0.58.0` - JIT compilation for performance
- `fastapi>=0.104.0` - Web framework for REST API
- `uvicorn>=0.24.0` - ASGI server
- `pydantic>=2.0.0` - Data validation

### Development Dependencies
- `pytest>=7.4.0` - Testing framework
- `pytest-cov>=4.1.0` - Coverage reporting
- `black>=23.0.0` - Code formatting
- `ruff>=0.1.0` - Linting

To install all dependencies:

```bash
pip install -r requirements.txt
```

---

## Verification

After installation, verify everything is working:

```bash
# 1. Validate code syntax
python3 validate_implementation.py

# 2. Run tests
pytest tests/unit/ -v

# 3. Start API server
python -m vectorflow.api.main

# 4. Check health endpoint
curl http://localhost:8000/health
```

Expected outputs:

1. **Validation**: `✅ SUCCESS: All files validated!`
2. **Tests**: All tests should pass
3. **Server**: Server starts on `http://localhost:8000`
4. **Health**: Returns `{"status": "healthy"}`

---

## Troubleshooting

### Common Issues

**Issue**: `ModuleNotFoundError: No module named 'numpy'`

**Solution**: Install dependencies
```bash
pip install -r requirements.txt
```

---

**Issue**: `python: command not found`

**Solution**: Use `python3` instead
```bash
python3 -m vectorflow.api.main
```

---

**Issue**: Port 8000 already in use

**Solution**: Use different port
```bash
python -m vectorflow.api.main --port 8080
```

---

**Issue**: Permission denied errors

**Solution**: Use virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Platform-Specific Instructions

### macOS

```bash
# Install Python if needed
brew install python@3.11

# Install VectorFlow
git clone https://github.com/yourusername/vectorflow.git
cd vectorflow
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Linux (Ubuntu/Debian)

```bash
# Install Python
sudo apt update
sudo apt install python3.11 python3-pip python3-venv

# Install VectorFlow
git clone https://github.com/yourusername/vectorflow.git
cd vectorflow
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Windows

```powershell
# Install Python from python.org

# Install VectorFlow
git clone https://github.com/yourusername/vectorflow.git
cd vectorflow
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

---

## Next Steps

After successful installation:

1. **Read**: [Quick Start Tutorial](QUICKSTART.md)
2. **Try**: [Basic Usage Example](../../examples/basic_usage.py)
3. **Explore**: [API Documentation](../api/README.md)

---

## Uninstallation

To remove VectorFlow:

```bash
# If installed from source
rm -rf vectorflow/

# If using virtual environment
deactivate
rm -rf venv/
```

---

Happy coding! 🚀
