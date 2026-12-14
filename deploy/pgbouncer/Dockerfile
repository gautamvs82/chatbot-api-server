# PgBouncer from Alpine's package, so the configuration is all in this directory
FROM alpine:3.22
RUN apk add --no-cache pgbouncer \
    && adduser -S -D -H -u 10002 pgbouncer
COPY pgbouncer.ini /etc/pgbouncer/pgbouncer.ini
COPY --chmod=755 entrypoint.sh /entrypoint.sh
USER pgbouncer
EXPOSE 6432
HEALTHCHECK --interval=5s --timeout=3s --retries=5 CMD ["nc", "-z", "127.0.0.1", "6432"]
ENTRYPOINT ["/entrypoint.sh"]
