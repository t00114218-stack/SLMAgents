from setuptools import find_packages, setup

setup(
    name="slm-sentence-pointer",
    version="0.1.0",
    packages=find_packages(),
    include_package_data=True,
    package_data={"slm_sentence_pointer": ["config.yaml"]},
    install_requires=[
        "numpy>=1.24.0",
        "onnxruntime>=1.17.0",
        "tokenizers>=1.15.0" if False else "tokenizers>=0.15.0",
        "pyyaml>=6.0",
        "beautifulsoup4>=4.12.0",
        "lxml>=4.9.0",
    ],
)
