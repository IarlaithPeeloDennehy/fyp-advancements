from setuptools import setup, find_packages

setup(
    name="pool-ai",
    version="1.0.0",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24",
        "opencv-python>=4.8",
        "pymunk>=6.5",
        "pygame>=2.5",
        "fastapi>=0.104",
        "uvicorn>=0.24",
        "python-multipart>=0.0.6",
        "anyio>=4.0",
        "Pillow>=10.0",
    ],
    extras_require={
        "dev": ["pytest>=7.4", "httpx>=0.25"],
    },
    entry_points={
        "console_scripts": [
            "pool-ai=pool_ai.app:main",
        ],
    },
)
