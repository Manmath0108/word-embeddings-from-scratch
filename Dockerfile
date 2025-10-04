FROM python:3.10

WORKDIR /app

RUN pip install --upgrade pip setuptools wheel

RUN pip install numpy==1.24.4

COPY requirements.txt .
RUN pip3 install -r requirements.txt --no-cache-dir

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]