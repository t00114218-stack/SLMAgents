from setuptools import setup

setup(
    name="slm-summarizer",
    version="0.1.3",
    description="A lightweight, CPU-optimized text summarizer powered by a local Small Language Model (SLM)",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="SLMAgents Core Team",
    author_email="maintainers@slmagents.org",
    url="https://github.com/SLMAgents TeamCV/SLM-Summarizer",
    packages=["slm_summarizer"],
    include_package_data=True,
    install_requires=[
        "onnxruntime-genai>=0.2.0",
        "huggingface_hub>=0.10.0",
        "pyyaml"
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ]
)
