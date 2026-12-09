FROM python:3.12-slim
WORKDIR /app
COPY ast_optimizer /app/ast_optimizer
ENV PYTHONPATH=/app PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN useradd --uid 10001 --create-home astopt
USER 10001:10001
ENTRYPOINT ["python", "-m", "ast_optimizer"]
