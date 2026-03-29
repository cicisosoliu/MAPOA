from setuptools import setup, find_packages

setup(
    name="mapoa",
    version="1.0.0",
    description="MAPOA: A Multi-Agentic Framework for Autonomous Online Public Opinion Analysis",
    author="Hao Liu, Rajesh Kumar, Yao Xiao, Fan Li, Qiang Liu, Yong Tang",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scikit-learn>=1.0.0",
        "scipy>=1.7.0",
        "networkx>=2.6.0",
        "matplotlib>=3.4.0",
        "seaborn>=0.11.0",
        "tqdm>=4.62.0",
        "joblib>=1.1.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0.0", "pytest-cov"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
