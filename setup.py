from setuptools import setup, find_packages

# Basic ML project dependencies
INSTALL_REQUIRES = [
    'numpy>=1.21.0',
    'pandas>=1.3.0',
    'scikit-learn>=1.0.0',
    'matplotlib>=3.4.0',
    'seaborn>=0.11.0',
    'jupyter>=1.0.0',
    'ipykernel>=6.0.0',
    'tqdm>=4.62.0',
    'pytest>=6.2.0',
]

setup(
    name="ml_project_setup",      # Project/package name
    version="0.0.1",              # Version
    author="moah0911",            # Your name
    author_email="stormshots0911@gmail.com",
    description="A template for ML projects with proper setup",
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    url="https://github.com/moah0911/ml_project_setup",
    packages=find_packages(),     # Automatically finds Python packages
    install_requires=INSTALL_REQUIRES,
    python_requires=">=3.10",     # Minimum Python version required
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Topic :: Scientific/Engineering',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
    ]
)
