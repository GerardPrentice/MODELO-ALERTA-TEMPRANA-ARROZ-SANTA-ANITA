#!/bin/bash
# Instalador de dependencias (CPU basta: no se requiere GPU)
python3 -m pip install --upgrade pip
pip install pandas numpy scipy statsmodels scikit-learn pdfplumber requests matplotlib tqdm
pip install csvkit
python3 -c "import sklearn, statsmodels, scipy; print('OK', sklearn.__version__, statsmodels.__version__, scipy.__version__)"
