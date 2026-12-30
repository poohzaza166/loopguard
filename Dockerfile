FROM python:3.13-slim

WORKDIR /app
COPY loopguard.py ./
COPY lg ./lg
RUN mkdir /data && chown 10001:10001 /data

# LOOPGUARD_DOCKER: listen for the published port, and look for the engine on the host by default
ENV LOOPGUARD_DOCKER=1 \
    LOOPGUARD_HOME=/data \
    LOOPGUARD_SERVER_HOST=0.0.0.0 \
    LOOPGUARD_SERVER_PORT=8099 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

USER 10001:10001
VOLUME /data
EXPOSE 8099
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s CMD ["python", "loopguard.py", "status"]
CMD ["python", "loopguard.py", "serve"]
