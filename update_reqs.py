import sklearn
import pandas
import numpy
import xgboost
import shap
import streamlit
import matplotlib
import seaborn

lines = [
    f"scikit-learn=={sklearn.__version__}",
    f"pandas=={pandas.__version__}",
    f"numpy=={numpy.__version__}",
    f"xgboost=={xgboost.__version__}",
    f"shap=={shap.__version__}",
    f"streamlit=={streamlit.__version__}",
    f"matplotlib=={matplotlib.__version__}",
    f"seaborn=={seaborn.__version__}",
    "jupyter",
    "nbformat"
]

with open('requirements.txt', 'w') as f:
    for line in lines:
        f.write(line + '\n')

print("requirements.txt updated with exact versions.")
