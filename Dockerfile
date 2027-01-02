# Jevstiller drop-in Jev proxy.
#   docker build -t jevstiller .                                   # CPU, ONNX Runtime, bge-small preloaded
#   docker build -t jevstiller --build-arg PRELOAD_ENCODER= .      # no preload (downloads on first start)
#   docker build -t jevstiller --build-arg EXTRAS=images --build-arg PRELOAD_IMAGES=siglip .
#                                                                  # questions about images (experimental); then run
#                                                                  # with -e JEVSTILLER_IMAGES=siglip
#   docker run -p 8080:8080 -v jevstiller-data:/data jevstiller
# An image with a model baked in never contacts the model hub: every model it is run with must be baked in, and one
# that isn't stops the server at start, naming the build argument that adds it (docs/deploy.md, "Models and the
# network").
# GPU: see docs/deploy.md (EXTRAS=gpu on a CUDA base image).
ARG PYTHON=3.12

FROM python:${PYTHON}-slim AS build
ARG EXTRAS=
WORKDIR /src
# Every tool and package is hash-checked: the build tools from build-requirements.txt, the dependencies from
# uv.lock. The project is built with those tools (no build isolation, so nothing unpinned is fetched), into its
# own directory (security audit run 3).
COPY build-requirements.txt ./
RUN pip install --no-cache-dir --require-hashes -r build-requirements.txt
COPY pyproject.toml uv.lock README.md LICENSE NOTICE ./
COPY jevstiller ./jevstiller
RUN uv export --locked --no-emit-project $(for e in $(echo "$EXTRAS" | tr ',' ' '); do printf -- '--extra %s ' "$e"; done) \
      -o requirements.txt \
 && pip wheel --no-cache-dir --wheel-dir /wheels -r requirements.txt \
 && pip wheel --no-cache-dir --no-deps --no-build-isolation --wheel-dir /dist .

FROM python:${PYTHON}-slim
ARG PRELOAD_ENCODER=small
ARG PRELOAD_IMAGES=
# An image encoder baked in makes the image offline, so the text encoder it always needs must be baked in too.
RUN if [ -n "$PRELOAD_IMAGES" ] && [ -z "$PRELOAD_ENCODER" ]; then \
      echo "PRELOAD_IMAGES needs PRELOAD_ENCODER: an image with a model baked in runs offline, so its text encoder" \
           "must be baked in too" >&2; exit 1; fi
RUN useradd --system --uid 10001 --home-dir /data --shell /usr/sbin/nologin jevstiller \
 && mkdir -p /data /models && chown jevstiller:jevstiller /data && chmod 700 /data
COPY --from=build /wheels /wheels
COPY --from=build /dist /dist
COPY --from=build /src/requirements.txt /tmp/requirements.txt
# pip goes once everything is installed: the server never runs it, and it brings its own CA bundle and advisories.
RUN pip install --no-cache-dir --no-index --find-links /wheels --require-hashes -r /tmp/requirements.txt \
 && pip install --no-cache-dir --no-index --no-deps /dist/*.whl \
 && pip uninstall --yes pip \
 && rm -rf /wheels /dist /tmp/requirements.txt
# ONNX Runtime reports to Microsoft unless it is told not to (docs/security.md). Set before anything here loads it.
ENV JEVSTILLER_DATA_DIR=/data \
    HF_HOME=/models \
    ORT_DISABLE_TELEMETRY=1 \
    PYTHONUNBUFFERED=1
# Bake the encoder into the image so the container needs no network except to Jev.
RUN if [ -n "$PRELOAD_ENCODER" ]; then \
      python -c "from jevstiller import load_encoder; load_encoder('${PRELOAD_ENCODER}', backend='onnx', device='cpu')"; \
    else chown jevstiller:jevstiller /models; fi && chmod -R a+rX /models   # else: downloaded at first start
# The image encoder too, when asked for (needs EXTRAS=images). Images stay off until JEVSTILLER_IMAGES is set.
RUN if [ -n "$PRELOAD_IMAGES" ]; then \
      python -c "from jevstiller.encoders import load_image_encoder; load_image_encoder('${PRELOAD_IMAGES}', device='cpu')" \
      && chmod -R a+rX /models; fi
# With a model baked in, never contact the model hub at runtime (PRELOAD_IMAGES comes with PRELOAD_ENCODER, above).
# Empty, i.e. off, when nothing was preloaded: then the encoder downloads on first start, into /models.
ENV JEVSTILLER_ENCODER=${PRELOAD_ENCODER:-small} \
    HF_HUB_OFFLINE=${PRELOAD_ENCODER:+1}
USER jevstiller
VOLUME /data
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2)" || exit 1
ENTRYPOINT ["jevstiller"]
CMD ["serve"]
