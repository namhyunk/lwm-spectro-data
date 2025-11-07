#!/usr/bin/env python3
"""
Setup script for LS Data package
"""

from setuptools import setup, find_packages
from setuptools.command.install import install
from pathlib import Path

# Read README for long description
readme_path = Path(__file__).parent / "README.md"
if readme_path.exists():
    with open(readme_path, "r", encoding="utf-8") as f:
        long_description = f.read()
else:
    long_description = "Improved Large-Scale Wireless Dataset Generation Pipeline"

# Read requirements
requirements = [
    "numpy>=1.21.0",
    "scipy>=1.7.0",
    "matplotlib>=3.4.0",
    "scikit-learn>=1.0.0",
    "pyyaml>=6.0",
    "h5py>=3.1.0",
    "tqdm>=4.62.0",
    "pandas>=1.3.0",
    "seaborn>=0.11.0"
]

class PostInstallCommand(install):
    """Post-installation hook to check for GNU Radio."""
    def run(self):
        install.run(self)
        # Check if GNU Radio is available
        try:
            import gnuradio
            print("✅ GNU Radio is already installed")
        except ImportError:
            print("\n" + "="*70)
            print("⚠️  GNU Radio not found!")
            print("="*70)
            print("GNU Radio is required for signal generation.")
            print("Please install it using conda:")
            print("  conda install -c conda-forge gnuradio")
            print("="*70 + "\n")

# Optional dependencies
extras_require = {
    "dev": [
        "pytest>=6.0.0",
        "pytest-cov>=2.12.0",
        "black>=21.0.0",
        "flake8>=3.9.0",
        "isort>=5.9.0",
        "mypy>=0.910"
    ],
    "advanced": [
        "tensorflow>=2.6.0",
        "torch>=1.9.0",
        "sionna>=0.11.0"
    ],
    "visualization": [
        "plotly>=5.0.0",
        "dash>=2.0.0",
        "jupyter>=1.0.0"
    ]
}

setup(
    name="ls-data",
    version="1.0.0",
    author="LS Data Research Team",
    author_email="research@ls-data.org",
    description="Improved Large-Scale Wireless Dataset Generation Pipeline",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/ls_data",
    packages=find_packages(),
    cmdclass={
        'install': PostInstallCommand,
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Communications",
        "Topic :: Scientific/Engineering :: Information Analysis"
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require=extras_require,
    entry_points={
        "console_scripts": [
            "ls-data-generate=examples.quick_start:main",
            "ls-data-validate=tools.validate_separation:main",
            "ls-data-compare=tools.compare_pipelines:main"
        ]
    },
    include_package_data=True,
    package_data={
        "ls_data": [
            "config/*.yaml",
            "docs/*.md"
        ]
    },
    zip_safe=False,
    keywords=[
        "wireless",
        "machine-learning",
        "signal-processing",
        "dataset-generation",
        "mcs-classification",
        "foundation-models",
        "spectrogram-analysis"
    ]
)

