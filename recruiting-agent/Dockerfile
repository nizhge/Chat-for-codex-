FROM python:3.12-slim
WORKDIR /app
RUN mkdir /data && chown 10001:10001 /data
COPY agent.py /app/agent.py
USER 10001:10001
ENV PYTHONUNBUFFERED=1 RECRUITING_DB=/data/recruiting.sqlite3 RECRUITING_HOST=0.0.0.0
EXPOSE 8765
CMD ["python", "agent.py"]
