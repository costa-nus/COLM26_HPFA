FROM python:3.11-slim

RUN pip install --no-cache-dir "pytest>=8,<10"

WORKDIR /tmp

