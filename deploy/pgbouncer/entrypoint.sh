#!/bin/sh
# Writes the user PgBouncer accepts from DB_USER and DB_PASSWORD, then starts it.
# PgBouncer uses the same password to log in to PostgreSQL.
set -eu
: "${DB_USER:?Set DB_USER}"
: "${DB_PASSWORD:?Set DB_PASSWORD}"
mkdir -p /tmp/pgbouncer
umask 077
# Double quotes in the values are doubled, as the file format requires
printf '"%s" "%s"\n' "$(printf %s "$DB_USER" | sed 's/"/""/g')" "$(printf %s "$DB_PASSWORD" | sed 's/"/""/g')" \
    > /tmp/pgbouncer/userlist.txt
exec pgbouncer /etc/pgbouncer/pgbouncer.ini
