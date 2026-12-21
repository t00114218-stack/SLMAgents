from setuptools import setup

setup(
    name="slm_orchestrator",
    version="0.1.3",
    description="A configurable semantic routing orchestrator powered by a local Small Language Model (SLM)",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="SLMAgents Core Team",
    author_email="maintainers@slmagents.org",
    url="https://github.com/SLMAgents TeamCV/SLM---Orchestrator",
    packages=["slm_orchestrator"],
    include_package_data=True,
    install_requires=[
        "onnxruntime-genai>=0.2.0",
        "huggingface_hub>=0.10.0",
        "pyyaml"
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ]
)
